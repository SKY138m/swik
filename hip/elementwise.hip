// Reference elementwise & utility kernels for RDNA4 (HIP C++):
//   - `my_hip_embed_lookup_f16`: decode one F16 embedding row into F32
//   - `my_hip_swiglu_f32`:       out[i] = silu(gate[i]) * up[i]
//   - `my_hip_add_inplace_f32`:  dst[i] += src[i]
//   - `my_hip_argmax_f32`:       single-block argmax over logits [n] -> 1 int32

#include "kernels.h"

#include <float.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>

#include "nano_wave.h"

#include "launch.h"

namespace {

__global__ void embed_lookup_f16_kernel(
    const __half* __restrict__ table,
    float* __restrict__        out,
    int32_t                    token_id,
    int32_t                    n_embd
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_embd) {
        out[i] = __half2float(table[static_cast<size_t>(token_id) * n_embd + i]);
    }
}

__global__ void embed_lookup_batch_f16_kernel(
    const __half* __restrict__  table,
    const int32_t* __restrict__ token_ids,
    float* __restrict__         out,
    int32_t                     m,
    int32_t                     n_embd
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < n_embd && t < m) {
        const int32_t tid = token_ids[t];
        out[static_cast<size_t>(t) * n_embd + i] =
            __half2float(table[static_cast<size_t>(tid) * n_embd + i]);
    }
}

__global__ void copy_f32_kernel(
    const float* __restrict__ src,
    float* __restrict__       dst,
    int32_t                   src_offset,
    int32_t                   n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[static_cast<size_t>(src_offset) + i];
    }
}

__global__ void sigmoid_elem_gate_f32_kernel(
    float* __restrict__       out,
    const float* __restrict__ gate,
    int32_t                   n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
}

__global__ void logit_scale_softcap_f32_kernel(
    float* __restrict__ logits,
    int32_t             n,
    float               scale,
    float               softcap
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        logits[i] = v;
    }
}

__global__ void swiglu_vec4_f32_kernel(
    const float4* __restrict__ gate,
    const float4* __restrict__ up,
    float4* __restrict__       out,
    int32_t                    n4
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 g = gate[i];
        const float4 u = up[i];
        float4 r;
        r.x = (g.x / (1.0f + expf(-g.x))) * u.x;
        r.y = (g.y / (1.0f + expf(-g.y))) * u.y;
        r.z = (g.z / (1.0f + expf(-g.z))) * u.z;
        r.w = (g.w / (1.0f + expf(-g.w))) * u.w;
        out[i] = r;
    }
}

__global__ void swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__       out,
    int32_t                   n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g    = gate[i];
        const float silu = g / (1.0f + expf(-g));
        out[i]           = silu * up[i];
    }
}

__global__ void add_inplace_f32_kernel(
    float* __restrict__       dst,
    const float* __restrict__ src,
    int32_t                   n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

// Scans of one row of logits by one workgroup.  A thread that loads one value,
// compares it and only then loads the next needs a memory round trip per value:
// 1024 of them for 262144 logits and 256 threads.  These loops ask for sixteen
// 128-bit words at once with 1024 threads, which leaves four round trips.
constexpr int kScanThreads = 1024;
constexpr int kScanWords = 16;

// Calls visit(index, value) for the values of this thread, by rising index.
template <class Visit>
__device__ __forceinline__ void scan_row(const float* r, int n, const Visit& visit) {
    const int n4 = n / 4;
    for (int i0 = threadIdx.x; i0 < n4; i0 += kScanThreads * kScanWords) {
        float4 v[kScanWords];
#pragma unroll
        for (int u = 0; u < kScanWords; ++u) {
            const int at = i0 + u * kScanThreads;
            __builtin_memcpy(&v[u], r + 4 * static_cast<size_t>(at < n4 ? at : i0), 16);
        }
#pragma unroll
        for (int u = 0; u < kScanWords; ++u) {
            const int at = i0 + u * kScanThreads;
            if (at < n4) {
                visit(4 * at, v[u].x);
                visit(4 * at + 1, v[u].y);
                visit(4 * at + 2, v[u].z);
                visit(4 * at + 3, v[u].w);
            }
        }
    }
    const int tail = n4 * 4 + threadIdx.x;
    if (tail < n) visit(tail, r[tail]);
}

// Largest value, then smallest index.
__device__ __forceinline__ void keep_best(float& v, int32_t& i, float ov, int32_t oi) {
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

__device__ __forceinline__ void best_of_wave(float& v, int32_t& i) {
    using namespace nano_wave;
    const auto swap = [&](float ov, uint32_t oi) { keep_best(v, i, ov, static_cast<int32_t>(oi)); };
    swap(swap16f(v), swap16(i));
    swap(swap_by8f(v), swap_by8(i));
    swap(swap8f<4>(v), swap8<4>(i));
    swap(swap8f<2>(v), swap8<2>(i));
    swap(swap8f<1>(v), swap8<1>(i));
}

__device__ __forceinline__ void argmax_row(const float* r, int n, int32_t* out) {
    __shared__ float   s_val[kScanThreads / 32];
    __shared__ int32_t s_idx[kScanThreads / 32];
    float   best_val = -FLT_MAX;
    int32_t best_idx = 0;
    scan_row(r, n, [&](int i, float v) {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    });
    best_of_wave(best_val, best_idx);
    const int tid = threadIdx.x;
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = best_val;
        s_idx[tid >> 5] = best_idx;
    }
    nano_wave::lds_barrier();
    if (tid < 32) {
        best_val = s_val[tid];
        best_idx = s_idx[tid];
        best_of_wave(best_val, best_idx);
        if (tid == 0) *out = best_idx;
    }
}

__global__ void __launch_bounds__(kScanThreads) argmax_f32_kernel(
    const float* __restrict__ data,
    int32_t* __restrict__     out_idx,
    int32_t                   n
) {
    argmax_row(data, n, out_idx);
}

} // namespace

extern "C" {

int32_t my_hip_embed_lookup_f16(
    const uint16_t* table_f16,
    float*          out_f32,
    int32_t         token_id,
    int32_t         n_embd,
    void*           stream
) {
    if (token_id < 0 || n_embd <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((n_embd + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        embed_lookup_f16_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const __half*>(table_f16), out_f32, token_id, n_embd
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_embed_lookup_batch_f16(
    const uint16_t* table_f16,
    const int32_t*  token_ids,
    float*          out_f32,
    int32_t         m,
    int32_t         n_embd,
    void*           stream
) {
    if (m <= 0 || n_embd <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((n_embd + block_size - 1) / block_size, m);
    hipLaunchKernelGGL(
        embed_lookup_batch_f16_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const __half*>(table_f16), token_ids, out_f32, m, n_embd
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_copy_f32(
    const float* src,
    float*       dst,
    int32_t      src_offset,
    int32_t      n,
    void*        stream
) {
    if (src_offset < 0 || n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((n + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        copy_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        src, dst, src_offset, n
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_swiglu_f32(
    const float* gate,
    const float* up,
    float*       out,
    int32_t      n,
    void*        stream
) {
    if (n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        const dim3 grid((n4 + block_size - 1) / block_size);
        hipLaunchKernelGGL(
            swiglu_vec4_f32_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            reinterpret_cast<const float4*>(gate),
            reinterpret_cast<const float4*>(up),
            reinterpret_cast<float4*>(out),
            n4
        );
    } else {
        const dim3 grid((n + block_size - 1) / block_size);
        hipLaunchKernelGGL(
            swiglu_f32_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            gate, up, out, n
        );
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_add_inplace_f32(
    float*       dst,
    const float* src,
    int32_t      n,
    void*        stream
) {
    if (n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((n + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        add_inplace_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        dst, src, n
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_argmax_f32(
    const float* data,
    int32_t*     out_idx,
    int32_t      n,
    void*        stream
) {
    if (n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 grid(1);
    const dim3 block(kScanThreads);
    hipLaunchKernelGGL(
        argmax_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        data, out_idx, n
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_sigmoid_elem_gate_f32(
    float*       out,
    const float* gate,
    int32_t      n,
    void*        stream
) {
    if (n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((n + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        sigmoid_elem_gate_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        out, gate, n
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_logit_scale_softcap_f32(
    float*  logits,
    int32_t n,
    float   scale,
    float   softcap,
    void*   stream
) {
    if (n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((n + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        logit_scale_softcap_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        logits, n, scale, softcap
    );
    return static_cast<int32_t>(hipGetLastError());
}

__global__ __launch_bounds__(256) void swiglu_to_f16_vec4_kernel(
    const float4* __restrict__ gate,
    const float4* __restrict__ up,
    uint2* __restrict__        out_f16,
    int32_t                    n4
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 g = gate[i];
    const float4 u = up[i];
    const float v0 = (g.x / (1.0f + expf(-g.x))) * u.x;
    const float v1 = (g.y / (1.0f + expf(-g.y))) * u.y;
    const float v2 = (g.z / (1.0f + expf(-g.z))) * u.z;
    const float v3 = (g.w / (1.0f + expf(-g.w))) * u.w;
    __half2 h0 = __floats2half2_rn(v0, v1);
    __half2 h1 = __floats2half2_rn(v2, v3);
    uint2 res;
    __builtin_memcpy(&res.x, &h0, 4);
    __builtin_memcpy(&res.y, &h1, 4);
    out_f16[i] = res;
}

__global__ __launch_bounds__(256) void sigmoid_elem_gate_to_f16_vec4_kernel(
    const float4* __restrict__ attn_out,
    const float4* __restrict__ gate,
    uint2* __restrict__        out_f16,
    int32_t                    n4
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a = attn_out[i];
    const float4 g = gate[i];
    const float v0 = a.x * (1.0f / (1.0f + expf(-g.x)));
    const float v1 = a.y * (1.0f / (1.0f + expf(-g.y)));
    const float v2 = a.z * (1.0f / (1.0f + expf(-g.z)));
    const float v3 = a.w * (1.0f / (1.0f + expf(-g.w)));
    __half2 h0 = __floats2half2_rn(v0, v1);
    __half2 h1 = __floats2half2_rn(v2, v3);
    uint2 res;
    __builtin_memcpy(&res.x, &h0, 4);
    __builtin_memcpy(&res.y, &h1, 4);
    out_f16[i] = res;
}

int32_t my_hip_swiglu_to_f16(
    const float* gate,
    const float* up,
    uint16_t*    out_f16,
    int32_t      n,
    void*        stream
) {
    if (n <= 0 || (n & 3) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int n4 = n >> 2;
    const dim3 block(256);
    const dim3 grid((n4 + 255) / 256);
    hipLaunchKernelGGL(
        swiglu_to_f16_vec4_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(gate),
        reinterpret_cast<const float4*>(up),
        reinterpret_cast<uint2*>(out_f16),
        n4
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_sigmoid_elem_gate_to_f16(
    const float* attn_out,
    const float* gate,
    uint16_t*    out_f16,
    int32_t      n,
    void*        stream
) {
    if (n <= 0 || (n & 3) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int n4 = n >> 2;
    const dim3 block(256);
    const dim3 grid((n4 + 255) / 256);
    hipLaunchKernelGGL(
        sigmoid_elem_gate_to_f16_vec4_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(attn_out),
        reinterpret_cast<const float4*>(gate),
        reinterpret_cast<uint2*>(out_f16),
        n4
    );
    return static_cast<int32_t>(hipGetLastError());
}

__global__ __launch_bounds__(256, 4) void swiglu_to_i8_blk256_kernel(
    const float4* __restrict__ gate4,
    const float4* __restrict__ up4,
    int8_t* __restrict__       out_i8,
    float* __restrict__        out_scales,
    float* __restrict__        out_sum16,
    int64_t                    n_blocks
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib  = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib >= n_blocks) return;

    const size_t base4 = static_cast<size_t>(ib) * 64 + lane * 2;
    const float4 g0 = gate4[base4];
    const float4 g1 = gate4[base4 + 1];
    const float4 u0 = up4[base4];
    const float4 u1 = up4[base4 + 1];

    auto silu = [](float x) { return x / (1.0f + expf(-x)); };
    float v[8];
    v[0] = silu(g0.x) * u0.x;
    v[1] = silu(g0.y) * u0.y;
    v[2] = silu(g0.z) * u0.z;
    v[3] = silu(g0.w) * u0.w;
    v[4] = silu(g1.x) * u1.x;
    v[5] = silu(g1.y) * u1.y;
    v[6] = silu(g1.z) * u1.z;
    v[7] = silu(g1.w) * u1.w;

    if (out_sum16 != nullptr) {
        const float s8 = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
        const float s16 = s8 + __shfl_xor(s8, 1);
        if ((lane & 1) == 0) out_sum16[static_cast<size_t>(ib) * 16 + (lane >> 1)] = s16;
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])))
    );
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    const float scale = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    uint2 pk;
    int8_t* p8 = reinterpret_cast<int8_t*>(&pk);
    #pragma unroll
    for (int e = 0; e < 8; ++e) p8[e] = static_cast<int8_t>(__float2int_rn(v[e] * inv_s));
    reinterpret_cast<uint2*>(out_i8)[static_cast<size_t>(ib) * 32 + lane] = pk;
    if (lane == 0) out_scales[ib] = scale;
}

__global__ __launch_bounds__(256, 4) void sigmoid_elem_gate_to_i8_blk256_kernel(
    const float4* __restrict__ attn4,
    const float4* __restrict__ gate4,
    int8_t* __restrict__       out_i8,
    float* __restrict__        out_scales,
    float* __restrict__        out_sum16,
    int64_t                    n_blocks
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib  = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib >= n_blocks) return;

    const size_t base4 = static_cast<size_t>(ib) * 64 + lane * 2;
    const float4 a0 = attn4[base4];
    const float4 a1 = attn4[base4 + 1];
    const float4 g0 = gate4[base4];
    const float4 g1 = gate4[base4 + 1];

    auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
    float v[8];
    v[0] = a0.x * sig(g0.x);
    v[1] = a0.y * sig(g0.y);
    v[2] = a0.z * sig(g0.z);
    v[3] = a0.w * sig(g0.w);
    v[4] = a1.x * sig(g1.x);
    v[5] = a1.y * sig(g1.y);
    v[6] = a1.z * sig(g1.z);
    v[7] = a1.w * sig(g1.w);

    if (out_sum16 != nullptr) {
        const float s8 = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
        const float s16 = s8 + __shfl_xor(s8, 1);
        if ((lane & 1) == 0) out_sum16[static_cast<size_t>(ib) * 16 + (lane >> 1)] = s16;
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])))
    );
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    const float scale = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    uint2 pk;
    int8_t* p8 = reinterpret_cast<int8_t*>(&pk);
    #pragma unroll
    for (int e = 0; e < 8; ++e) p8[e] = static_cast<int8_t>(__float2int_rn(v[e] * inv_s));
    reinterpret_cast<uint2*>(out_i8)[static_cast<size_t>(ib) * 32 + lane] = pk;
    if (lane == 0) out_scales[ib] = scale;
}

int32_t my_hip_swiglu_to_i8_blk256(
    const float* gate,
    const float* up,
    int8_t*      out_i8,
    float*       out_scales,
    float*       out_sum16,
    int64_t      n,
    void*        stream
) {
    if (n <= 0 || (n & 255) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int64_t n_blocks = n >> 8;
    hipLaunchKernelGGL(
        swiglu_to_i8_blk256_kernel,
        dim3(static_cast<unsigned int>((n_blocks + 7) / 8)), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(gate),
        reinterpret_cast<const float4*>(up),
        out_i8, out_scales, out_sum16, n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_sigmoid_elem_gate_to_i8_blk256(
    const float* attn_out,
    const float* gate,
    int8_t*      out_i8,
    float*       out_scales,
    float*       out_sum16,
    int64_t      n,
    void*        stream
) {
    if (n <= 0 || (n & 255) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int64_t n_blocks = n >> 8;
    hipLaunchKernelGGL(
        sigmoid_elem_gate_to_i8_blk256_kernel,
        dim3(static_cast<unsigned int>((n_blocks + 7) / 8)), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(attn_out),
        reinterpret_cast<const float4*>(gate),
        out_i8, out_scales, out_sum16, n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

// ============================================================================
// Speculative Verify & DFlash-2 Utility Kernels
// ============================================================================

__global__ __launch_bounds__(kScanThreads) void argmax_batch_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__     out_ids,
    int32_t                   n_vocab
) {
    const int row = blockIdx.x;
    argmax_row(logits + static_cast<size_t>(row) * n_vocab, n_vocab, out_ids + row);
}

// Per row, the tokens at most `window` below the row's best token.  A row of
// `out` holds 2 * (cap + 1) words: the number found (may exceed cap), up to cap
// ids, an unused word, and the logits of those ids.
__global__ __launch_bounds__(kScanThreads) void shortlist_f32_kernel(
    const float* __restrict__   logits,
    const int32_t* __restrict__ best,
    uint32_t* __restrict__      out,
    int32_t                     n_vocab,
    int32_t                     cap,
    float                       window
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* r = logits + static_cast<size_t>(row) * n_vocab;
    uint32_t* o = out + static_cast<size_t>(row) * 2 * (cap + 1);
    __shared__ unsigned int s_found;
    if (tid == 0) s_found = 0u;
    __syncthreads();
    const float floor = r[best[row]] - window;
    scan_row(r, n_vocab, [&](int i, float v) {
        if (v >= floor) {
            const unsigned int at = atomicAdd(&s_found, 1u);
            if (at < static_cast<unsigned int>(cap)) {
                o[1 + at] = static_cast<uint32_t>(i);
                reinterpret_cast<float*>(o)[cap + 1 + at] = v;
            }
        }
    });
    __syncthreads();
    if (tid == 0) o[0] = s_found;
}

// Per-row Top-16 over [m, n_vocab] logits with logit_scale + softcap applied to the top-16 winners.
__global__ __launch_bounds__(512) void topk_logits_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__     out_ids,    // [m, top_k]
    float* __restrict__       out_scores, // [m, top_k]
    int32_t                   n_vocab,
    int32_t                   top_k,
    float                     scale,
    float                     softcap
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const float* r = logits + static_cast<size_t>(row) * n_vocab;

    // One DRAM pass per row.  Each thread keeps its eight best entries; the
    // 512 x 8 candidate pool is large enough for the 16- and 32-entry selector
    // lists used by Glimmer and Nano DFlash-2.
    constexpr int32_t BUF = 8;
    float   bv[BUF];
    int32_t bi[BUF];
    #pragma unroll
    for (int32_t j = 0; j < BUF; ++j) {
        bv[j] = -FLT_MAX;
        bi[j] = 0;
    }

    for (int i = tid; i < n_vocab; i += 512) {
        const float v = r[i];
        if (v > bv[BUF - 1]) {
            int pos = BUF - 1;
            while (pos > 0 && (v > bv[pos - 1] || (v == bv[pos - 1] && i < bi[pos - 1]))) {
                bv[pos] = bv[pos - 1];
                bi[pos] = bi[pos - 1];
                --pos;
            }
            bv[pos] = v;
            bi[pos] = i;
        }
    }

    __shared__ float   s_val[512];
    __shared__ int32_t s_idx[512];
    int cur_slot = 0;

    for (int k = 0; k < top_k; ++k) {
        s_val[tid] = (cur_slot < BUF) ? bv[cur_slot] : -FLT_MAX;
        s_idx[tid] = (cur_slot < BUF) ? bi[cur_slot] : 0;
        __syncthreads();
        for (int s = 256; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_val[tid + s] > s_val[tid] ||
                    (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                    s_val[tid] = s_val[tid + s];
                    s_idx[tid] = s_idx[tid + s];
                }
            }
            __syncthreads();
        }
        const int32_t win_idx = s_idx[0];
        if (tid == 0) {
            out_ids[static_cast<size_t>(row) * top_k + k] = win_idx;
            const float raw = s_val[0];
            const float sc = (softcap > 0.0f)
                ? (softcap * tanhf((raw * scale) / softcap))
                : (raw * scale);
            out_scores[static_cast<size_t>(row) * top_k + k] = sc;
        }
        if (cur_slot < BUF && bi[cur_slot] == win_idx) {
            ++cur_slot;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void copy_tap_f32_kernel(
    const float* __restrict__ src,  // [m, dim]
    float* __restrict__       taps, // [m, n_taps * dim]
    int32_t                   m,
    int32_t                   dim,
    int32_t                   tap_idx,
    int32_t                   n_taps
) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || i >= dim) return;
    taps[(static_cast<size_t>(row) * n_taps + tap_idx) * dim + i] =
        src[static_cast<size_t>(row) * dim + i];
}

__global__ __launch_bounds__(256) void dflash_conv_f32_kernel(
    const float* __restrict__ x,     // [rows, H]
    const float* __restrict__ delta, // [rows, 2, ck, H / cg]
    const float* __restrict__ base,  // [2, ck, H]
    float* __restrict__       out,   // [rows, H]
    int32_t                   H,
    int32_t                   side,
    int32_t                   ck,
    int32_t                   cg
) {
    const int b = blockIdx.x;
    const int ng = H / cg;
    const size_t dstride = static_cast<size_t>(2 * ck * ng);
    const size_t row = static_cast<size_t>(b) * H;
    const float* dl = delta + static_cast<size_t>(b) * dstride
                    + static_cast<size_t>(side) * ck * ng;
    const float* bc = base + static_cast<size_t>(side) * ck * H;
    for (int c = threadIdx.x; c < H; c += 256) {
        const int g = c / cg;
        float v = 0.0f;
        for (int tap = 0; tap < ck && tap <= b; ++tap) {
            const float w = bc[static_cast<size_t>(tap) * H + c]
                          + dl[static_cast<size_t>(tap) * ng + g];
            v = fmaf(w, x[row - static_cast<size_t>(tap) * H + c], v);
        }
        out[row + c] = v;
    }
}

__global__ __launch_bounds__(256) void dflash_conv_add_rms_norm_f32_kernel(
    float* __restrict__       res_io, // [rows, H]
    const float* __restrict__ branch, // [rows, H]
    const float* __restrict__ delta,  // [rows, 2, ck, H / cg]
    const float* __restrict__ base,   // [2, ck, H]
    const float* __restrict__ norm_w, // [H]
    float* __restrict__       out_norm, // [rows - norm_start, H]
    int32_t                   H,
    int32_t                   side,
    float                     eps,
    int32_t                   norm_start,
    int32_t                   ck,
    int32_t                   cg
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int ng = H / cg;
    const size_t dstride = static_cast<size_t>(2 * ck * ng);
    const size_t row = static_cast<size_t>(b) * H;
    const float* dl = delta + static_cast<size_t>(b) * dstride
                    + static_cast<size_t>(side) * ck * ng;
    const float* bc = base + static_cast<size_t>(side) * ck * H;

    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const int g = c / cg;
        float v = 0.0f;
        for (int tap = 0; tap < ck && tap <= b; ++tap) {
            const float w = bc[static_cast<size_t>(tap) * H + c]
                          + dl[static_cast<size_t>(tap) * ng + g];
            v = fmaf(w, branch[row - static_cast<size_t>(tap) * H + c], v);
        }
        const float rv = res_io[row + c] + v;
        res_io[row + c] = rv;
        ss = fmaf(rv, rv, ss);
    }
    if (norm_w == nullptr || out_norm == nullptr || b < norm_start) return;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv = rsqrtf(tot / static_cast<float>(H) + eps);

    const size_t orow = static_cast<size_t>(b - norm_start) * H;
    for (int c = tid; c < H; c += 256) {
        out_norm[orow + c] = res_io[row + c] * inv * norm_w[c];
    }
}

int32_t my_hip_argmax_batch_f32(
    const float* logits,
    int32_t*     out_ids,
    int32_t      m,
    int32_t      n_vocab,
    void*        stream
) {
    if (m <= 0 || n_vocab <= 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        argmax_batch_f32_kernel,
        dim3(m), dim3(kScanThreads), 0, static_cast<hipStream_t>(stream),
        logits, out_ids, n_vocab
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_shortlist_f32(
    const float*   logits,
    const int32_t* best,
    uint32_t*      out,
    int32_t        m,
    int32_t        n_vocab,
    int32_t        cap,
    float          window,
    void*          stream
) {
    if (m <= 0 || n_vocab <= 0 || cap <= 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        shortlist_f32_kernel,
        dim3(m), dim3(kScanThreads), 0, static_cast<hipStream_t>(stream),
        logits, best, out, n_vocab, cap, window
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_topk16_logits_f32(
    const float* logits,
    int32_t*     out_ids,
    float*       out_scores,
    int32_t      m,
    int32_t      n_vocab,
    float        scale,
    float        softcap,
    void*        stream
) {
    if (m <= 0 || n_vocab < 16) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        topk_logits_f32_kernel,
        dim3(m), dim3(512), 0, static_cast<hipStream_t>(stream),
        logits, out_ids, out_scores, n_vocab, 16, scale, softcap
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_topk_logits_f32(
    const float* logits,
    int32_t*     out_ids,
    float*       out_scores,
    int32_t      m,
    int32_t      n_vocab,
    int32_t      top_k,
    float        scale,
    float        softcap,
    void*        stream
) {
    if (m <= 0 || top_k <= 0 || top_k > 32 || n_vocab < top_k) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        topk_logits_f32_kernel,
        dim3(m), dim3(512), 0, static_cast<hipStream_t>(stream),
        logits, out_ids, out_scores, n_vocab, top_k, scale, softcap
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_copy_tap_f32(
    const float* src,
    float*       taps,
    int32_t      m,
    int32_t      dim,
    int32_t      tap_idx,
    int32_t      n_taps,
    void*        stream
) {
    if (m <= 0 || dim <= 0 || tap_idx < 0 || tap_idx >= n_taps) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        copy_tap_f32_kernel,
        dim3((dim + 255) / 256, m), dim3(256), 0, static_cast<hipStream_t>(stream),
        src, taps, m, dim, tap_idx, n_taps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_conv_f32(
    const float* x,
    const float* delta,
    const float* base,
    float*       out,
    int32_t      rows,
    int32_t      H,
    int32_t      side,
    int32_t      ck,
    int32_t      cg,
    void*        stream
) {
    if (rows <= 0 || H <= 0 || ck <= 0 || cg <= 0 || H % cg != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        dflash_conv_f32_kernel,
        dim3(rows), dim3(256), 0, static_cast<hipStream_t>(stream),
        x, delta, base, out, H, side, ck, cg
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_conv_add_rms_norm_f32(
    float*       res_io,
    const float* branch,
    const float* delta,
    const float* base,
    const float* norm_w,
    float*       out_norm,
    int32_t      rows,
    int32_t      H,
    int32_t      side,
    float        eps,
    int32_t      norm_start,
    int32_t      ck,
    int32_t      cg,
    void*        stream
) {
    if (rows <= 0 || H <= 0 || ck <= 0 || cg <= 0 || H % cg != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        dflash_conv_add_rms_norm_f32_kernel,
        dim3(rows), dim3(256), 0, static_cast<hipStream_t>(stream),
        res_io, branch, delta, base, norm_w, out_norm, H, side, eps, norm_start, ck, cg
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
