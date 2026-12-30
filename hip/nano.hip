// NemoChonk (Nano) GPU kernels.
//
// Hyper-connection streams use the layout [tokens][streams][dim].  This file
// provides the three-stream read/write steps, a fused read + RMSNorm, the
// relu-square activation, and a fused relu-square + Q8_1 quantizer.

#include "kernels.h"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float wave32_allreduce_sum_nano(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float wave32_allreduce_max_nano(float v) {
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ int32_t wave32_allreduce_sum_i32_nano(int32_t v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

// Same block layout as Q81Block in quant_matmul.hip (40 bytes).
struct NanoQ81Block {
    float d;
    float s;
    int32_t q[8];
};
static_assert(sizeof(NanoQ81Block) == 40, "Q8_1 block must stay 40 bytes");

__device__ __forceinline__ float nanos_rms_sum(const float4 xv, float partial) {
    partial = fmaf(xv.x, xv.x, partial);
    partial = fmaf(xv.y, xv.y, partial);
    partial = fmaf(xv.z, xv.z, partial);
    partial = fmaf(xv.w, xv.w, partial);
    return partial;
}

__device__ __forceinline__ float nano_relu_sqr(float x) {
    // CPU: y = 16 * tanh(x / 16); relu(y)^2.
    const float y = 16.0f * tanhf(x * 0.0625f);
    const float r = y > 0.0f ? y : 0.0f;
    return r * r;
}

__global__ void nano_read_streams_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ read_w,
    float* __restrict__       out,
    int32_t                   m,
    int32_t                   n_streams,
    int32_t                   dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= dim || t >= m) {
        return;
    }

    float sum = 0.0f;
    for (int s = 0; s < n_streams; ++s) {
        const float x = streams[(static_cast<size_t>(t) * n_streams + s) * dim + i];
        sum = __fadd_rn(sum, __fmul_rn(read_w[s], x));
    }
    out[static_cast<size_t>(t) * dim + i] = sum;
}

// Fused read + RMSNorm.  One block of 128 threads handles one token.  The
// first pass writes the weighted sum into `out`; the second pass applies the
// exact same arithmetic as rms_norm_vec4_kernel in rms_norm.hip.  Keeping the
// intermediate in `out` makes the fused and unfused paths bitwise identical.
__global__ void nano_read_streams_rmsnorm_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ read_w,
    const float* __restrict__ weight,
    float* __restrict__       out,
    int32_t                   m,
    int32_t                   n_streams,
    int32_t                   dim,
    float                     eps
) {
    const int t = blockIdx.x;
    if (t >= m) {
        return;
    }

    const int tid = threadIdx.x; // 0..127
    float* row_out = out + static_cast<size_t>(t) * dim;

    for (int i = tid; i < dim; i += 128) {
        float sum = 0.0f;
        for (int s = 0; s < n_streams; ++s) {
            const float x = streams[(static_cast<size_t>(t) * n_streams + s) * dim + i];
            sum = __fadd_rn(sum, __fmul_rn(read_w[s], x));
        }
        row_out[i] = sum;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    const int dim4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(row_out);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* o4 = reinterpret_cast<float4*>(row_out);

    float partial = 0.0f;
    for (int i = tid; i < dim4; i += 128) {
        partial = nanos_rms_sum(x4[i], partial);
    }
    partial = wave32_allreduce_sum_nano(partial);

    __shared__ float wave_sums[4];
    if (lane == 0) {
        wave_sums[wave_id] = partial;
    }
    __syncthreads();

    const float total = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(dim) + eps);

    for (int i = tid; i < dim4; i += 128) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        float4 ov = {
            xv.x * inv_rms * wv.x,
            xv.y * inv_rms * wv.y,
            xv.z * inv_rms * wv.z,
            xv.w * inv_rms * wv.w
        };
        o4[i] = ov;
    }
}

__global__ void nano_write_streams_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ mix,
    const float* __restrict__ write_w,
    const float* __restrict__ update,
    float* __restrict__       out,
    int32_t                   m,
    int32_t                   n_streams,
    int32_t                   dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= dim || t >= m) {
        return;
    }

    const float* srow = streams + static_cast<size_t>(t) * n_streams * dim;
    float* orow = out + static_cast<size_t>(t) * n_streams * dim;
    const float u = update[static_cast<size_t>(t) * dim + i];

    for (int o = 0; o < n_streams; ++o) {
        float v = 0.0f;
        for (int s = 0; s < n_streams; ++s) {
            v = __fadd_rn(v, __fmul_rn(mix[o * n_streams + s], srow[static_cast<size_t>(s) * dim + i]));
        }
        v = __fadd_rn(v, __fmul_rn(write_w[o], u));
        orow[static_cast<size_t>(o) * dim + i] = v;
    }
}

// In-place hyper-connection write.  Every thread reads all of its input
// stream values before writing any output, so aliasing `streams` and `out`
// preserves the same arithmetic as nano_write_streams_kernel.
__global__ void nano_write_streams_inplace_kernel(
    float*       streams,
    const float* __restrict__ mix,
    const float* __restrict__ write_w,
    const float* __restrict__ update,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= dim || t >= m) {
        return;
    }

    float* srow = streams + static_cast<size_t>(t) * n_streams * dim;
    const float u = update[static_cast<size_t>(t) * dim + i];
    float x[8];
    for (int s = 0; s < n_streams; ++s) {
        x[s] = srow[static_cast<size_t>(s) * dim + i];
    }
    for (int o = 0; o < n_streams; ++o) {
        float v = 0.0f;
        for (int s = 0; s < n_streams; ++s) {
            v = __fadd_rn(v, __fmul_rn(mix[o * n_streams + s], x[s]));
        }
        v = __fadd_rn(v, __fmul_rn(write_w[o], u));
        srow[static_cast<size_t>(o) * dim + i] = v;
    }
}

__global__ void nano_relu_sqr_kernel(
    const float* __restrict__ x,
    float* __restrict__       out,
    int32_t                   n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = nano_relu_sqr(x[i]);
    }
}

__global__ void __launch_bounds__(256) nano_relu_sqr_q8_1_kernel(
    const float* __restrict__ x,
    NanoQ81Block* __restrict__ out,
    int32_t                    n_blocks
) {
    const int lane = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int ib = blockIdx.x * 8 + wave_id;
    if (ib >= n_blocks) {
        return;
    }

    const float v = nano_relu_sqr(x[static_cast<size_t>(ib) * 32 + lane]);
    const float amax = wave32_allreduce_max_nano(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t qi = __float2int_rn(v * inv_d);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;

    const int32_t sum_q = wave32_allreduce_sum_i32_nano(qi);
    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));

    const uint32_t b0 = qb;
    const uint32_t b1 = __shfl_down(qb, 1);
    const uint32_t b2 = __shfl_down(qb, 2);
    const uint32_t b3 = __shfl_down(qb, 3);
    if ((lane & 3) == 0) {
        out[ib].q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        out[ib].d = d;
        out[ib].s = d * static_cast<float>(sum_q);
    }
}

} // namespace

extern "C" {

int32_t my_hip_nano_read_streams_f32(
    const float* streams,
    const float* read_w,
    float*       out,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    void*        stream
) {
    if (m <= 0 || n_streams <= 0 || dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((dim + 255) / 256, m);
    hipLaunchKernelGGL(
        nano_read_streams_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        streams, read_w, out, m, n_streams, dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_read_streams_rmsnorm_f32(
    const float* streams,
    const float* read_w,
    const float* weight,
    float*       out,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    float        eps,
    void*        stream
) {
    if (m <= 0 || n_streams <= 0 || dim <= 0 || (dim & 3) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(m);
    hipLaunchKernelGGL(
        nano_read_streams_rmsnorm_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        streams, read_w, weight, out, m, n_streams, dim, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_write_streams_f32(
    const float* streams,
    const float* mix,
    const float* write_w,
    const float* update,
    float*       out,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    void*        stream
) {
    if (m <= 0 || n_streams <= 0 || dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((dim + 255) / 256, m);
    hipLaunchKernelGGL(
        nano_write_streams_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        streams, mix, write_w, update, out, m, n_streams, dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_write_streams_inplace_f32(
    float*       streams,
    const float* mix,
    const float* write_w,
    const float* update,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    void*        stream
) {
    if (m <= 0 || n_streams <= 0 || n_streams > 8 || dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((dim + 255) / 256, m);
    hipLaunchKernelGGL(
        nano_write_streams_inplace_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        streams, mix, write_w, update, m, n_streams, dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_relu_sqr_f32(
    const float* x,
    float*       out,
    int32_t      n,
    void*        stream
) {
    if (n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((n + 255) / 256);
    hipLaunchKernelGGL(
        nano_relu_sqr_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, out, n
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_relu_sqr_q8_1_f32(
    const float* x,
    uint8_t*     out_q8_1,
    int32_t      n_elems,
    void*        stream
) {
    if (n_elems <= 0 || (n_elems & 31) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int32_t n_blocks = n_elems >> 5;
    const dim3 block(256);
    const dim3 grid((n_blocks + 7) / 8);
    hipLaunchKernelGGL(
        nano_relu_sqr_q8_1_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, reinterpret_cast<NanoQ81Block*>(out_q8_1), n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
