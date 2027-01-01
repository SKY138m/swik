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

constexpr int kArgmaxThreads = 256;

__global__ void argmax_f32_kernel(
    const float* __restrict__ data,
    int32_t* __restrict__     out_idx,
    int32_t                   n
) {
    float   best_val = -FLT_MAX;
    int32_t best_idx = 0;

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = data[i];
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }

    __shared__ float   s_val[kArgmaxThreads];
    __shared__ int32_t s_idx[kArgmaxThreads];
    s_val[threadIdx.x] = best_val;
    s_idx[threadIdx.x] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float   v2 = s_val[threadIdx.x + stride];
            int32_t i2 = s_idx[threadIdx.x + stride];
            if (v2 > s_val[threadIdx.x] || (v2 == s_val[threadIdx.x] && i2 < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = v2;
                s_idx[threadIdx.x] = i2;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out_idx[0] = s_idx[0];
    }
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
    const dim3 block(kArgmaxThreads);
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

__global__ __launch_bounds__(256) void argmax_batch_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__     out_ids,
    int32_t                   n_vocab
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* r = logits + static_cast<size_t>(row) * n_vocab;

    float best_val = -FLT_MAX;
    int32_t best_idx = 0;
    for (int i = tid; i < n_vocab; i += 256) {
        const float v = r[i];
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[tid] = best_val;
    s_idx[tid] = best_idx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] ||
                (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[row] = s_idx[0];
}

// Per-row Top-16 over [m, n_vocab] logits with logit_scale + softcap applied to the top-16 winners.
__global__ __launch_bounds__(512) void topk16_logits_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__     out_ids,    // [m, 16]
    float* __restrict__       out_scores, // [m, 16]
    int32_t                   n_vocab,
    float                     scale,
    float                     softcap
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const float* r = logits + static_cast<size_t>(row) * n_vocab;

    // 1-pass per-thread Top-4 (512 x 4 = 2048 candidates -> exact Top-16 in 1 DRAM pass!)
    float   bv[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    int32_t bi[4] = {0, 0, 0, 0};

    for (int i = tid; i < n_vocab; i += 512) {
        const float v = r[i];
        if (v > bv[3]) {
            int pos = 3;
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

    for (int k = 0; k < 16; ++k) {
        s_val[tid] = (cur_slot < 4) ? bv[cur_slot] : -FLT_MAX;
        s_idx[tid] = (cur_slot < 4) ? bi[cur_slot] : 0;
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
            out_ids[row * 16 + k] = win_idx;
            const float raw = s_val[0];
            const float sc = (softcap > 0.0f)
                ? (softcap * tanhf((raw * scale) / softcap))
                : (raw * scale);
            out_scores[row * 16 + k] = sc;
        }
        if (cur_slot < 4 && bi[cur_slot] == win_idx) {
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
    const float* __restrict__ delta, // [rows, 1664]
    const float* __restrict__ base,  // [2, 2, H]
    float* __restrict__       out,   // [rows, H]
    int32_t                   H,
    int32_t                   side
) {
    const int b = blockIdx.x;
    const size_t row = static_cast<size_t>(b) * H;
    const float* dl = delta + static_cast<size_t>(b) * 1664 + side * 832;
    const float* bc = base + static_cast<size_t>(side) * 2 * H;
    const float* bp = bc + H;
    for (int c = threadIdx.x; c < H; c += 256) {
        const int g = c >> 4;
        float v = (bc[c] + dl[g]) * x[row + c];
        if (b > 0) {
            v = fmaf(bp[c] + dl[416 + g], x[row - H + c], v);
        }
        out[row + c] = v;
    }
}

__global__ __launch_bounds__(256) void dflash_conv_add_rms_norm_f32_kernel(
    float* __restrict__       res_io, // [rows, H]
    const float* __restrict__ branch, // [rows, H]
    const float* __restrict__ delta,  // [rows, 1664]
    const float* __restrict__ base,   // [2, 2, H]
    const float* __restrict__ norm_w, // [H]
    float* __restrict__       out_norm, // [rows - norm_start, H]
    int32_t                   H,
    int32_t                   side,
    float                     eps,
    int32_t                   norm_start
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const size_t row = static_cast<size_t>(b) * H;
    const float* dl = delta + static_cast<size_t>(b) * 1664 + side * 832;
    const float* bc = base + static_cast<size_t>(side) * 2 * H;
    const float* bp = bc + H;

    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const int g = c >> 4;
        float v = (bc[c] + dl[g]) * branch[row + c];
        if (b > 0) {
            v = fmaf(bp[c] + dl[416 + g], branch[row - H + c], v);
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

struct ArgmaxPair {
    float   val;
    int32_t idx;
};

__global__ __launch_bounds__(256) void argmax_batch_pass1_f32_kernel(
    const float* __restrict__ logits,
    ArgmaxPair* __restrict__  parts,
    int32_t                   n_vocab,
    int32_t                   n_blocks
) {
    const int row = blockIdx.y;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const float* r = logits + static_cast<size_t>(row) * n_vocab;

    float best_val = -FLT_MAX;
    int32_t best_idx = 0;
    const int start = bid * 1024 + tid * 4;
    if (start + 3 < n_vocab) {
        const float4 v = *reinterpret_cast<const float4*>(r + start);
        if (v.x > best_val || (v.x == best_val && start < best_idx))     { best_val = v.x; best_idx = start; }
        if (v.y > best_val || (v.y == best_val && start + 1 < best_idx)) { best_val = v.y; best_idx = start + 1; }
        if (v.z > best_val || (v.z == best_val && start + 2 < best_idx)) { best_val = v.z; best_idx = start + 2; }
        if (v.w > best_val || (v.w == best_val && start + 3 < best_idx)) { best_val = v.w; best_idx = start + 3; }
    } else {
        for (int i = start; i < start + 4 && i < n_vocab; ++i) {
            const float v = r[i];
            if (v > best_val || (v == best_val && i < best_idx)) { best_val = v; best_idx = i; }
        }
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_val, off);
        const int32_t oi = __shfl_xor(best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
    }
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = best_val;
        s_idx[tid >> 5] = best_idx;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        parts[static_cast<size_t>(row) * n_blocks + bid] = {bv, bi};
    }
}

__global__ __launch_bounds__(256) void argmax_batch_pass2_f32_kernel(
    const ArgmaxPair* __restrict__ parts,
    int32_t* __restrict__          out_ids,
    int32_t                        n_blocks
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const ArgmaxPair* p = parts + static_cast<size_t>(row) * n_blocks;
    float best_val = -FLT_MAX;
    int32_t best_idx = 0;
    for (int i = tid; i < n_blocks; i += 256) {
        const ArgmaxPair ap = p[i];
        if (ap.val > best_val || (ap.val == best_val && ap.idx < best_idx)) {
            best_val = ap.val;
            best_idx = ap.idx;
        }
    }
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_val, off);
        const int32_t oi = __shfl_xor(best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
    }
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = best_val;
        s_idx[tid >> 5] = best_idx;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        out_ids[row] = bi;
    }
}

int32_t my_hip_argmax_batch_fast_f32(
    const float* logits,
    void*        scratch,
    int32_t*     out_ids,
    int32_t      m,
    int32_t      n_vocab,
    void*        stream
) {
    if (m <= 0 || n_vocab <= 0 || !scratch) return static_cast<int32_t>(hipErrorInvalidValue);
    const int n_blocks = (n_vocab + 1023) / 1024;
    auto* parts = reinterpret_cast<ArgmaxPair*>(scratch);
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        argmax_batch_pass1_f32_kernel,
        dim3(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>(m)),
        dim3(256), 0, st,
        logits, parts, n_vocab, n_blocks
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int32_t>(err);
    hipLaunchKernelGGL(
        argmax_batch_pass2_f32_kernel,
        dim3(static_cast<unsigned int>(m)), dim3(256), 0, st,
        parts, out_ids, n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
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
        dim3(m), dim3(256), 0, static_cast<hipStream_t>(stream),
        logits, out_ids, n_vocab
    );
    return static_cast<int32_t>(hipGetLastError());
}

struct Topk16Pair {
    float   val;
    int32_t idx;
};

constexpr int kTopkChunks = 32;

// Pass 1: (kTopkChunks, m) blocks x 256 threads, float4 coalesced loads -> exact per-chunk Top-16.
__global__ __launch_bounds__(256) void topk16_pass1_f32_kernel(
    const float* __restrict__ logits,
    Topk16Pair* __restrict__  partials, // [m, kTopkChunks, 16]
    int32_t                   n_vocab
) {
    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    const int tid   = threadIdx.x; // 0..255
    const float* r  = logits + static_cast<size_t>(row) * n_vocab;

    const int n_vec4 = n_vocab >> 2;
    const int v_start = (chunk * n_vec4) / kTopkChunks;
    const int v_end   = ((chunk + 1) * n_vec4) / kTopkChunks;
    const float4* r4  = reinterpret_cast<const float4*>(r);

    float   bv[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    int32_t bi[4] = {0, 0, 0, 0};

    auto consider = [&](float v, int32_t idx) {
        if (v > bv[3] || (v == bv[3] && idx < bi[3])) {
            int pos = 3;
            while (pos > 0 && (v > bv[pos - 1] || (v == bv[pos - 1] && idx < bi[pos - 1]))) {
                bv[pos] = bv[pos - 1];
                bi[pos] = bi[pos - 1];
                --pos;
            }
            bv[pos] = v;
            bi[pos] = idx;
        }
    };

    for (int vi = v_start + tid; vi < v_end; vi += 256) {
        const float4 fv = r4[vi];
        const int32_t base = vi << 2;
        consider(fv.x, base + 0);
        consider(fv.y, base + 1);
        consider(fv.z, base + 2);
        consider(fv.w, base + 3);
    }
    if (chunk == kTopkChunks - 1) {
        const int tail = (n_vec4 << 2) + tid;
        if (tail < n_vocab) consider(r[tail], tail);
    }

    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    int cur_slot = 0;
    Topk16Pair* out = partials + (static_cast<size_t>(row) * kTopkChunks + chunk) * 16;

    for (int k = 0; k < 16; ++k) {
        s_val[tid] = (cur_slot < 4) ? bv[cur_slot] : -FLT_MAX;
        s_idx[tid] = (cur_slot < 4) ? bi[cur_slot] : 0;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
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
            out[k] = Topk16Pair{s_val[0], win_idx};
        }
        if (cur_slot < 4 && bi[cur_slot] == win_idx) {
            ++cur_slot;
        }
        __syncthreads();
    }
}

// Pass 2: m blocks x 512 threads (32 chunks x 16 = 512 candidates) -> exact Top-16.
__global__ __launch_bounds__(512) void topk16_pass2_f32_kernel(
    const Topk16Pair* __restrict__ partials, // [m, 512]
    int32_t* __restrict__          out_ids,
    float* __restrict__            out_scores,
    float                          scale,
    float                          softcap
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const Topk16Pair p = partials[static_cast<size_t>(row) * (kTopkChunks * 16) + tid];
    float   my_val = p.val;
    int32_t my_idx = p.idx;

    __shared__ float   s_val[512];
    __shared__ int32_t s_idx[512];

    for (int k = 0; k < 16; ++k) {
        s_val[tid] = my_val;
        s_idx[tid] = my_idx;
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
            out_ids[row * 16 + k] = win_idx;
            const float raw = s_val[0];
            const float sc = (softcap > 0.0f)
                ? (softcap * tanhf((raw * scale) / softcap))
                : (raw * scale);
            out_scores[row * 16 + k] = sc;
        }
        if (my_idx == win_idx && my_val == s_val[0]) {
            my_val = -FLT_MAX;
        }
        __syncthreads();
    }
}

int32_t my_hip_topk16_logits_fast_f32(
    const float* logits,
    void*        scratch,
    int32_t*     out_ids,
    float*       out_scores,
    int32_t      m,
    int32_t      n_vocab,
    float        scale,
    float        softcap,
    void*        stream
) {
    if (!logits || !scratch || !out_ids || !out_scores || m <= 0 || n_vocab < 16) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (n_vocab < kTopkChunks * 64) {
        return my_hip_topk16_logits_f32(logits, out_ids, out_scores, m, n_vocab, scale, softcap, stream);
    }
    Topk16Pair* partials = reinterpret_cast<Topk16Pair*>(scratch);
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        topk16_pass1_f32_kernel,
        dim3(kTopkChunks, m), dim3(256), 0, st,
        logits, partials, n_vocab
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int32_t>(err);
    hipLaunchKernelGGL(
        topk16_pass2_f32_kernel,
        dim3(m), dim3(512), 0, st,
        partials, out_ids, out_scores, scale, softcap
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
        topk16_logits_f32_kernel,
        dim3(m), dim3(512), 0, static_cast<hipStream_t>(stream),
        logits, out_ids, out_scores, n_vocab, scale, softcap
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
    void*        stream
) {
    if (rows <= 0 || H <= 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        dflash_conv_f32_kernel,
        dim3(rows), dim3(256), 0, static_cast<hipStream_t>(stream),
        x, delta, base, out, H, side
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
    void*        stream
) {
    if (rows <= 0 || H <= 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        dflash_conv_add_rms_norm_f32_kernel,
        dim3(rows), dim3(256), 0, static_cast<hipStream_t>(stream),
        res_io, branch, delta, base, norm_w, out_norm, H, side, eps, norm_start
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
