// Fast wave32 float4 RMSNorm kernels for RDNA4 (HIP C++).
//
// Computes for each row r in [0, n_rows):
//   out[r, i] = (x[r, i] / sqrt(mean_j(x[r, j]^2) + eps)) * weight[i]
//
// Specializations:
//   - dim == 128 (per-head QK-Norm): 1 wave32 per row (32 lanes x float4 = 128),
//     zero shared memory and zero __syncthreads().
//   - dim % 4 == 0 (hidden dim = 2048): 4 waves (128 threads) per row with
//     float4 vectorized loads/stores and wave32 __shfl_xor reduction (only 1 sync).

#include "kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ float wave32_allreduce_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

// 4 waves/block -> 4 rows of dim=128 per block, zero __syncthreads()!
__global__ void rms_norm_d128_wave32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__       out,
    int32_t                   n_rows,
    float                     eps
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= n_rows) {
        return;
    }

    const size_t off = static_cast<size_t>(row) * 128 + lane * 4;
    const float4 xv  = *reinterpret_cast<const float4*>(x + off);
    const float4 wv  = *reinterpret_cast<const float4*>(weight + lane * 4);

    float s = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
    s = wave32_allreduce_sum(s);

    const float inv_rms = 1.0f / sqrtf(s * (1.0f / 128.0f) + eps);
    float4 ov = {
        xv.x * inv_rms * wv.x,
        xv.y * inv_rms * wv.y,
        xv.z * inv_rms * wv.z,
        xv.w * inv_rms * wv.w
    };
    *reinterpret_cast<float4*>(out + off) = ov;
}

// 4 waves (128 threads) per row for dim % 4 == 0 (e.g. dim = 2048).
__global__ void rms_norm_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__       out,
    int32_t                   n_rows,
    int32_t                   dim,
    float                     eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    const int tid     = threadIdx.x; // 0..127
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;    // 0..3
    const int dim4    = dim >> 2;

    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * dim);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4*       o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(row) * dim);

    float partial = 0.0f;
    for (int i = tid; i < dim4; i += 128) {
        const float4 xv = x4[i];
        partial = fmaf(xv.x, xv.x, partial);
        partial = fmaf(xv.y, xv.y, partial);
        partial = fmaf(xv.z, xv.z, partial);
        partial = fmaf(xv.w, xv.w, partial);
    }

    partial = wave32_allreduce_sum(partial);

    __shared__ float wave_sums[4];
    if (lane == 0) {
        wave_sums[wave_id] = partial;
    }
    __syncthreads();

    const float total   = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(dim) + eps);

    if (w4 != nullptr) {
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
    } else {
        for (int i = tid; i < dim4; i += 128) {
            const float4 xv = x4[i];
            float4 ov = {
                xv.x * inv_rms,
                xv.y * inv_rms,
                xv.z * inv_rms,
                xv.w * inv_rms
            };
            o4[i] = ov;
        }
    }
}

// Fused residual add + RMSNorm: x[i] += delta[i]; norm_out[i] = rms_norm(x, weight)[i].
// Eliminates 48 kernel launches and 48 full-hidden VRAM round-trips per token.
__global__ void add_rms_norm_vec4_kernel(
    float* __restrict__       x,
    const float* __restrict__ delta,
    const float* __restrict__ weight,
    float* __restrict__       norm_out,
    int32_t                   n_rows,
    int32_t                   dim,
    float                     eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;
    const int dim4    = dim >> 2;

    float4*       x4 = reinterpret_cast<float4*>(x + static_cast<size_t>(row) * dim);
    const float4* d4 = reinterpret_cast<const float4*>(delta + static_cast<size_t>(row) * dim);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4*       o4 = reinterpret_cast<float4*>(norm_out + static_cast<size_t>(row) * dim);

    float partial = 0.0f;
    for (int i = tid; i < dim4; i += 128) {
        float4 xv = x4[i];
        const float4 dv = d4[i];
        xv.x += dv.x;
        xv.y += dv.y;
        xv.z += dv.z;
        xv.w += dv.w;
        x4[i] = xv;
        partial = fmaf(xv.x, xv.x, partial);
        partial = fmaf(xv.y, xv.y, partial);
        partial = fmaf(xv.z, xv.z, partial);
        partial = fmaf(xv.w, xv.w, partial);
    }

    partial = wave32_allreduce_sum(partial);

    __shared__ float wave_sums[4];
    if (lane == 0) {
        wave_sums[wave_id] = partial;
    }
    __syncthreads();

    const float total   = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(dim) + eps);

    if (w4 != nullptr) {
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
    } else {
        for (int i = tid; i < dim4; i += 128) {
            const float4 xv = x4[i];
            float4 ov = {
                xv.x * inv_rms,
                xv.y * inv_rms,
                xv.z * inv_rms,
                xv.w * inv_rms
            };
            o4[i] = ov;
        }
    }
}

constexpr int kFallbackThreads = 256;

// Fused post-norm + residual add + next RMSNorm (dim == 2048 fast register path + generic vec4 path):
//   x += rms_norm(delta, post_weight, eps)
//   if (next_weight != nullptr) norm_out = rms_norm(x, next_weight, eps)
__global__ __launch_bounds__(128) void post_norm_add_rms_norm_d2048_kernel(
    float* __restrict__       x,
    const float* __restrict__ delta,
    const float* __restrict__ post_weight,
    const float* __restrict__ next_weight,
    float* __restrict__       norm_out,
    int32_t                   n_rows,
    float                     eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    const int tid     = threadIdx.x; // 0..127
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;

    float4*       x4  = reinterpret_cast<float4*>(x + static_cast<size_t>(row) * 2048);
    const float4* d4  = reinterpret_cast<const float4*>(delta + static_cast<size_t>(row) * 2048);
    const float4* pw4 = reinterpret_cast<const float4*>(post_weight);

    float4 d_reg[4];
    float partial_d = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 128;
        const float4 dv = d4[idx];
        d_reg[k] = dv;
        partial_d = fmaf(dv.x, dv.x, partial_d);
        partial_d = fmaf(dv.y, dv.y, partial_d);
        partial_d = fmaf(dv.z, dv.z, partial_d);
        partial_d = fmaf(dv.w, dv.w, partial_d);
    }

    partial_d = wave32_allreduce_sum(partial_d);
    __shared__ float wave_sums[4];
    if (lane == 0) {
        wave_sums[wave_id] = partial_d;
    }
    __syncthreads();

    const float total_d   = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]);
    const float inv_rms_d = 1.0f / sqrtf(total_d * (1.0f / 2048.0f) + eps);

    float4 x_reg[4];
    float partial_x = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 128;
        float4 xv        = x4[idx];
        const float4 pwv = pw4[idx];
        const float4 dv  = d_reg[k];
        xv.x += dv.x * inv_rms_d * pwv.x;
        xv.y += dv.y * inv_rms_d * pwv.y;
        xv.z += dv.z * inv_rms_d * pwv.z;
        xv.w += dv.w * inv_rms_d * pwv.w;
        x4[idx]  = xv;
        x_reg[k] = xv;
        partial_x = fmaf(xv.x, xv.x, partial_x);
        partial_x = fmaf(xv.y, xv.y, partial_x);
        partial_x = fmaf(xv.z, xv.z, partial_x);
        partial_x = fmaf(xv.w, xv.w, partial_x);
    }

    if (next_weight == nullptr) {
        return;
    }

    partial_x = wave32_allreduce_sum(partial_x);
    __syncthreads();
    if (lane == 0) {
        wave_sums[wave_id] = partial_x;
    }
    __syncthreads();

    const float total_x   = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]);
    const float inv_rms_x = 1.0f / sqrtf(total_x * (1.0f / 2048.0f) + eps);

    const float4* nw4 = reinterpret_cast<const float4*>(next_weight);
    float4*       o4  = reinterpret_cast<float4*>(norm_out + static_cast<size_t>(row) * 2048);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx    = tid + k * 128;
        const float4 xv  = x_reg[k];
        const float4 nwv = nw4[idx];
        o4[idx] = float4{
            xv.x * inv_rms_x * nwv.x,
            xv.y * inv_rms_x * nwv.y,
            xv.z * inv_rms_x * nwv.z,
            xv.w * inv_rms_x * nwv.w
        };
    }
}

__global__ void post_norm_add_rms_norm_vec4_kernel(
    float* __restrict__       x,
    const float* __restrict__ delta,
    const float* __restrict__ post_weight,
    const float* __restrict__ next_weight,
    float* __restrict__       norm_out,
    int32_t                   n_rows,
    int32_t                   dim,
    float                     post_eps,
    float                     next_eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;
    const int dim4    = dim >> 2;

    float4*       x4  = reinterpret_cast<float4*>(x + static_cast<size_t>(row) * dim);
    const float4* d4  = reinterpret_cast<const float4*>(delta + static_cast<size_t>(row) * dim);
    const float4* pw4 = reinterpret_cast<const float4*>(post_weight);

    float partial_d = 0.0f;
    for (int i = tid; i < dim4; i += 128) {
        const float4 dv = d4[i];
        partial_d = fmaf(dv.x, dv.x, partial_d);
        partial_d = fmaf(dv.y, dv.y, partial_d);
        partial_d = fmaf(dv.z, dv.z, partial_d);
        partial_d = fmaf(dv.w, dv.w, partial_d);
    }
    partial_d = wave32_allreduce_sum(partial_d);
    __shared__ float wave_sums[4];
    if (lane == 0) wave_sums[wave_id] = partial_d;
    __syncthreads();
    const float inv_rms_d = 1.0f / sqrtf(((wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3])) / static_cast<float>(dim) + post_eps);

    float partial_x = 0.0f;
    for (int i = tid; i < dim4; i += 128) {
        float4 xv        = x4[i];
        const float4 dv  = d4[i];
        const float4 pwv = pw4[i];
        xv.x += dv.x * inv_rms_d * pwv.x;
        xv.y += dv.y * inv_rms_d * pwv.y;
        xv.z += dv.z * inv_rms_d * pwv.z;
        xv.w += dv.w * inv_rms_d * pwv.w;
        x4[i] = xv;
        partial_x = fmaf(xv.x, xv.x, partial_x);
        partial_x = fmaf(xv.y, xv.y, partial_x);
        partial_x = fmaf(xv.z, xv.z, partial_x);
        partial_x = fmaf(xv.w, xv.w, partial_x);
    }
    if (next_weight == nullptr) return;

    partial_x = wave32_allreduce_sum(partial_x);
    __syncthreads();
    if (lane == 0) wave_sums[wave_id] = partial_x;
    __syncthreads();
    const float inv_rms_x = 1.0f / sqrtf(((wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3])) / static_cast<float>(dim) + next_eps);

    const float4* nw4 = reinterpret_cast<const float4*>(next_weight);
    float4*       o4  = reinterpret_cast<float4*>(norm_out + static_cast<size_t>(row) * dim);
    for (int i = tid; i < dim4; i += 128) {
        const float4 xv  = x4[i];
        const float4 nwv = nw4[i];
        o4[i] = float4{
            xv.x * inv_rms_x * nwv.x,
            xv.y * inv_rms_x * nwv.y,
            xv.z * inv_rms_x * nwv.z,
            xv.w * inv_rms_x * nwv.w
        };
    }
}

__global__ void rms_norm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__       out,
    int32_t                   n_rows,
    int32_t                   dim,
    float                     eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    const float* x_row = x + static_cast<size_t>(row) * dim;
    float*       o_row = out + static_cast<size_t>(row) * dim;

    float partial = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x_row[i];
        partial += v * v;
    }

    __shared__ float smem[kFallbackThreads];
    smem[threadIdx.x] = partial;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }
        __syncthreads();
    }

    const float inv_rms = 1.0f / sqrtf(smem[0] / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        o_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

} // namespace

extern "C" {

int32_t my_hip_rms_norm_f32(
    const float* x,
    const float* weight,
    float*       out,
    int32_t      n_rows,
    int32_t      dim,
    float        eps,
    void*        stream
) {
    if (n_rows <= 0 || dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (dim == 128) {
        const dim3 block(128); // 4 waves -> 4 rows
        const dim3 grid((n_rows + 3) / 4);
        hipLaunchKernelGGL(
            rms_norm_d128_wave32_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            x, weight, out, n_rows, eps
        );
    } else if ((dim & 3) == 0) {
        const dim3 block(128);
        const dim3 grid(n_rows);
        hipLaunchKernelGGL(
            rms_norm_vec4_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            x, weight, out, n_rows, dim, eps
        );
    } else {
        const dim3 grid(n_rows);
        const dim3 block(kFallbackThreads);
        hipLaunchKernelGGL(
            rms_norm_f32_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            x, weight, out, n_rows, dim, eps
        );
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_add_rms_norm_f32(
    float*       x,
    const float* delta,
    const float* weight,
    float*       norm_out,
    int32_t      n_rows,
    int32_t      dim,
    float        eps,
    void*        stream
) {
    if (n_rows <= 0 || dim <= 0 || (dim & 3) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(n_rows);
    hipLaunchKernelGGL(
        add_rms_norm_vec4_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, delta, weight, norm_out, n_rows, dim, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_post_norm_add_rms_norm_f32(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    float*       norm_out,
    int32_t      n_rows,
    int32_t      dim,
    float        eps,
    void*        stream
) {
    if (n_rows <= 0 || dim <= 0 || (dim & 3) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(n_rows);
    if (dim == 2048) {
        hipLaunchKernelGGL(
            post_norm_add_rms_norm_d2048_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            x, delta, post_weight, next_weight, norm_out, n_rows, eps
        );
    } else {
        hipLaunchKernelGGL(
            post_norm_add_rms_norm_vec4_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            x, delta, post_weight, next_weight, norm_out, n_rows, dim, eps, eps
        );
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_post_norm_add_rms_norm_eps_f32(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    float*       norm_out,
    int32_t      n_rows,
    int32_t      dim,
    float        post_eps,
    float        next_eps,
    void*        stream
) {
    if (n_rows <= 0 || dim <= 0 || (dim & 3) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(n_rows);
    hipLaunchKernelGGL(
        post_norm_add_rms_norm_vec4_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, delta, post_weight, next_weight, norm_out, n_rows, dim, post_eps, next_eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

__global__ __launch_bounds__(256) void post_norm_add_rms_norm_to_f16_vec4_kernel(
    float* __restrict__       x,
    const float* __restrict__ delta,
    const float* __restrict__ post_weight,
    const float* __restrict__ next_weight,
    uint16_t* __restrict__    norm_out_f16,
    int32_t                   n_rows,
    int32_t                   dim,
    float                     post_eps,
    float                     next_eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave_id = tid >> 5; // 0..7
    const int dim4    = dim >> 2;

    float4*       x4  = reinterpret_cast<float4*>(x + static_cast<size_t>(row) * dim);
    const float4* d4  = reinterpret_cast<const float4*>(delta + static_cast<size_t>(row) * dim);
    const float4* pw4 = reinterpret_cast<const float4*>(post_weight);

    float partial_d = 0.0f;
    for (int idx = tid; idx < dim4; idx += 256) {
        const float4 dv = d4[idx];
        partial_d = fmaf(dv.x, dv.x, partial_d);
        partial_d = fmaf(dv.y, dv.y, partial_d);
        partial_d = fmaf(dv.z, dv.z, partial_d);
        partial_d = fmaf(dv.w, dv.w, partial_d);
    }
    partial_d = wave32_allreduce_sum(partial_d);
    __shared__ float wave_sums[8];
    if (lane == 0) wave_sums[wave_id] = partial_d;
    __syncthreads();

    float total_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_d += wave_sums[w];
    const float inv_rms_d = rsqrtf(total_d / static_cast<float>(dim) + post_eps);

    float partial_x = 0.0f;
    for (int idx = tid; idx < dim4; idx += 256) {
        float4 xv        = x4[idx];
        const float4 pwv = pw4[idx];
        const float4 dv  = d4[idx];
        xv.x = fmaf(dv.x * inv_rms_d, pwv.x, xv.x);
        xv.y = fmaf(dv.y * inv_rms_d, pwv.y, xv.y);
        xv.z = fmaf(dv.z * inv_rms_d, pwv.z, xv.z);
        xv.w = fmaf(dv.w * inv_rms_d, pwv.w, xv.w);
        x4[idx] = xv;
        partial_x = fmaf(xv.x, xv.x, partial_x);
        partial_x = fmaf(xv.y, xv.y, partial_x);
        partial_x = fmaf(xv.z, xv.z, partial_x);
        partial_x = fmaf(xv.w, xv.w, partial_x);
    }
    if (next_weight == nullptr || norm_out_f16 == nullptr) return;

    partial_x = wave32_allreduce_sum(partial_x);
    __syncthreads();
    if (lane == 0) wave_sums[wave_id] = partial_x;
    __syncthreads();

    float total_x = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_x += wave_sums[w];
    const float inv_rms_x = rsqrtf(total_x / static_cast<float>(dim) + next_eps);

    const float4* nw4 = reinterpret_cast<const float4*>(next_weight);
    uint2*        o2  = reinterpret_cast<uint2*>(norm_out_f16 + static_cast<size_t>(row) * dim);
    for (int idx = tid; idx < dim4; idx += 256) {
        const float4 xv  = x4[idx];
        const float4 nwv = nw4[idx];
        __half2 h0 = __floats2half2_rn(xv.x * inv_rms_x * nwv.x, xv.y * inv_rms_x * nwv.y);
        __half2 h1 = __floats2half2_rn(xv.z * inv_rms_x * nwv.z, xv.w * inv_rms_x * nwv.w);
        uint2 out;
        __builtin_memcpy(&out.x, &h0, 4);
        __builtin_memcpy(&out.y, &h1, 4);
        o2[idx] = out;
    }
}

int32_t my_hip_post_norm_add_rms_norm_eps_to_f16(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    uint16_t*    norm_out_f16,
    int32_t      n_rows,
    int32_t      dim,
    float        post_eps,
    float        next_eps,
    void*        stream
) {
    if (n_rows <= 0 || dim <= 0 || (dim & 3) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        post_norm_add_rms_norm_to_f16_vec4_kernel,
        dim3(n_rows), dim3(256), 0, static_cast<hipStream_t>(stream),
        x, delta, post_weight, next_weight, norm_out_f16, n_rows, dim, post_eps, next_eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

#define RMS_LDS_BARRIER()                                               \
    do {                                                                \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
        __builtin_amdgcn_s_barrier();                                   \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
    } while (0)

__global__ __launch_bounds__(256) void post_norm_add_rms_norm_to_i8_blk256_kernel(
    float* __restrict__       x,
    const float* __restrict__ delta,
    const float* __restrict__ post_weight,
    const float* __restrict__ next_weight,
    int8_t* __restrict__      norm_out_i8,
    float* __restrict__       norm_out_scales,
    float* __restrict__       norm_out_sum16,
    int32_t                   n_rows,
    int32_t                   dim,
    float                     post_eps,
    float                     next_eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;
    const int dim4    = dim >> 2;

    float4*       x4  = reinterpret_cast<float4*>(x + static_cast<size_t>(row) * dim);
    const float4* d4  = reinterpret_cast<const float4*>(delta + static_cast<size_t>(row) * dim);
    const float4* pw4 = reinterpret_cast<const float4*>(post_weight);
    __shared__ float wave_sums[8];

    if (dim == 6656) {
        // Cache all 7 float4s per thread in registers (eliminates 2 redundant global passes)
        // and keep the exact stride-256 reduction order for bit-exact inv_rms_d/inv_rms_x.
        constexpr int kDim4 = 1664;
        float4 d_reg[7];
        float partial_d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            const int idx = tid + j * 256;
            if (idx < kDim4) {
                const float4 dv = d4[idx];
                d_reg[j] = dv;
                partial_d = fmaf(dv.x, dv.x, partial_d);
                partial_d = fmaf(dv.y, dv.y, partial_d);
                partial_d = fmaf(dv.z, dv.z, partial_d);
                partial_d = fmaf(dv.w, dv.w, partial_d);
            }
        }
        partial_d = wave32_allreduce_sum(partial_d);
        if (lane == 0) wave_sums[wave_id] = partial_d;
        RMS_LDS_BARRIER();

        float total_d = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_d += wave_sums[w];
        const float inv_rms_d = rsqrtf(total_d / 6656.0f + post_eps);

        __shared__ float4 s_x4[kDim4];
        float partial_x = 0.0f;
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            const int idx = tid + j * 256;
            if (idx < kDim4) {
                float4 xv        = x4[idx];
                const float4 pwv = pw4[idx];
                const float4 dv  = d_reg[j];
                xv.x = fmaf(dv.x * inv_rms_d, pwv.x, xv.x);
                xv.y = fmaf(dv.y * inv_rms_d, pwv.y, xv.y);
                xv.z = fmaf(dv.z * inv_rms_d, pwv.z, xv.z);
                xv.w = fmaf(dv.w * inv_rms_d, pwv.w, xv.w);
                x4[idx]   = xv;
                s_x4[idx] = xv;
                partial_x = fmaf(xv.x, xv.x, partial_x);
                partial_x = fmaf(xv.y, xv.y, partial_x);
                partial_x = fmaf(xv.z, xv.z, partial_x);
                partial_x = fmaf(xv.w, xv.w, partial_x);
            }
        }
        if (next_weight == nullptr || norm_out_i8 == nullptr || norm_out_scales == nullptr) return;

        partial_x = wave32_allreduce_sum(partial_x);
        RMS_LDS_BARRIER();
        if (lane == 0) wave_sums[wave_id] = partial_x;
        RMS_LDS_BARRIER();

        float total_x = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_x += wave_sums[w];
        const float inv_rms_x = rsqrtf(total_x / 6656.0f + next_eps);

        const float4* nw4 = reinterpret_cast<const float4*>(next_weight);
        constexpr int n_blk = 26;
        uint2* out_u2 = reinterpret_cast<uint2*>(norm_out_i8 + static_cast<size_t>(row) * 6656);
        float* out_sc = norm_out_scales + static_cast<size_t>(row) * n_blk;
        float* out_s16 = norm_out_sum16 ? (norm_out_sum16 + static_cast<size_t>(row) * (n_blk * 16)) : nullptr;

        for (int blk = wave_id; blk < n_blk; blk += 8) {
            const int base4 = blk * 64 + lane * 2;
            const float4 x0  = s_x4[base4];
            const float4 x1  = s_x4[base4 + 1];
            const float4 nw0 = nw4[base4];
            const float4 nw1 = nw4[base4 + 1];
            float v[8];
            v[0] = x0.x * inv_rms_x * nw0.x;
            v[1] = x0.y * inv_rms_x * nw0.y;
            v[2] = x0.z * inv_rms_x * nw0.z;
            v[3] = x0.w * inv_rms_x * nw0.w;
            v[4] = x1.x * inv_rms_x * nw1.x;
            v[5] = x1.y * inv_rms_x * nw1.y;
            v[6] = x1.z * inv_rms_x * nw1.z;
            v[7] = x1.w * inv_rms_x * nw1.w;

            if (out_s16 != nullptr) {
                const float s8 = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
                const float s16 = s8 + __shfl_xor(s8, 1);
                if ((lane & 1) == 0) out_s16[blk * 16 + (lane >> 1)] = s16;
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
            out_u2[blk * 32 + lane] = pk;
            if (lane == 0) out_sc[blk] = scale;
        }
        return;
    }

    float partial_d = 0.0f;
    for (int idx = tid; idx < dim4; idx += 256) {
        const float4 dv = d4[idx];
        partial_d = fmaf(dv.x, dv.x, partial_d);
        partial_d = fmaf(dv.y, dv.y, partial_d);
        partial_d = fmaf(dv.z, dv.z, partial_d);
        partial_d = fmaf(dv.w, dv.w, partial_d);
    }
    partial_d = wave32_allreduce_sum(partial_d);
    if (lane == 0) wave_sums[wave_id] = partial_d;
    RMS_LDS_BARRIER();

    float total_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_d += wave_sums[w];
    const float inv_rms_d = rsqrtf(total_d / static_cast<float>(dim) + post_eps);

    float partial_x = 0.0f;
    for (int idx = tid; idx < dim4; idx += 256) {
        float4 xv        = x4[idx];
        const float4 pwv = pw4[idx];
        const float4 dv  = d4[idx];
        xv.x = fmaf(dv.x * inv_rms_d, pwv.x, xv.x);
        xv.y = fmaf(dv.y * inv_rms_d, pwv.y, xv.y);
        xv.z = fmaf(dv.z * inv_rms_d, pwv.z, xv.z);
        xv.w = fmaf(dv.w * inv_rms_d, pwv.w, xv.w);
        x4[idx] = xv;
        partial_x = fmaf(xv.x, xv.x, partial_x);
        partial_x = fmaf(xv.y, xv.y, partial_x);
        partial_x = fmaf(xv.z, xv.z, partial_x);
        partial_x = fmaf(xv.w, xv.w, partial_x);
    }
    if (next_weight == nullptr || norm_out_i8 == nullptr || norm_out_scales == nullptr) return;

    partial_x = wave32_allreduce_sum(partial_x);
    RMS_LDS_BARRIER();
    if (lane == 0) wave_sums[wave_id] = partial_x;
    RMS_LDS_BARRIER();

    float total_x = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_x += wave_sums[w];
    const float inv_rms_x = rsqrtf(total_x / static_cast<float>(dim) + next_eps);

    const float4* nw4 = reinterpret_cast<const float4*>(next_weight);
    const int n_blk = dim >> 8;
    uint2* out_u2 = reinterpret_cast<uint2*>(norm_out_i8 + static_cast<size_t>(row) * dim);
    float* out_sc = norm_out_scales + static_cast<size_t>(row) * n_blk;
    float* out_s16 = norm_out_sum16 ? (norm_out_sum16 + static_cast<size_t>(row) * (n_blk * 16)) : nullptr;

    for (int blk = wave_id; blk < n_blk; blk += 8) {
        const int base4 = blk * 64 + lane * 2;
        const float4 x0  = x4[base4];
        const float4 x1  = x4[base4 + 1];
        const float4 nw0 = nw4[base4];
        const float4 nw1 = nw4[base4 + 1];
        float v[8];
        v[0] = x0.x * inv_rms_x * nw0.x;
        v[1] = x0.y * inv_rms_x * nw0.y;
        v[2] = x0.z * inv_rms_x * nw0.z;
        v[3] = x0.w * inv_rms_x * nw0.w;
        v[4] = x1.x * inv_rms_x * nw1.x;
        v[5] = x1.y * inv_rms_x * nw1.y;
        v[6] = x1.z * inv_rms_x * nw1.z;
        v[7] = x1.w * inv_rms_x * nw1.w;

        if (out_s16 != nullptr) {
            const float s8 = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
            const float s16 = s8 + __shfl_xor(s8, 1);
            if ((lane & 1) == 0) out_s16[blk * 16 + (lane >> 1)] = s16;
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
        out_u2[blk * 32 + lane] = pk;
        if (lane == 0) out_sc[blk] = scale;
    }
}

} // extern "C"

// Bit-exact fused split-K partial sum + post_norm + residual add + next RMSNorm + blk256 INT8 quantize
// for dim == 6656 (eliminates 104 sum_splitk_partials launches & 218 MB intermediate DRAM traffic).
// Preserves the exact split-K sum order (s=0..nsk-1) and stride-256 RMS reduction order -> 0 ULP!
template <int NSK>
__global__ __launch_bounds__(256) void post_norm_add_rms_norm_splitk_to_i8_blk256_6656_kernel(
    float* __restrict__       x,
    const float* __restrict__ delta_parts, // [nsk, n_rows, 6656]
    const float* __restrict__ post_weight,
    const float* __restrict__ next_weight,
    int8_t* __restrict__      norm_out_i8,
    float* __restrict__       norm_out_scales,
    float* __restrict__       norm_out_sum16,
    int32_t                   n_rows,
    int32_t                   nsk_dyn,
    float                     post_eps,
    float                     next_eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;
    constexpr int kDim4 = 1664;
    const size_t split_stride4 = static_cast<size_t>(n_rows) * kDim4;
    const int nsk = (NSK > 0) ? NSK : nsk_dyn;

    float4*       x4  = reinterpret_cast<float4*>(x + static_cast<size_t>(row) * 6656);
    const float4* d4  = reinterpret_cast<const float4*>(delta_parts + static_cast<size_t>(row) * 6656);
    const float4* pw4 = reinterpret_cast<const float4*>(post_weight);
    __shared__ float wave_sums[8];

    float4 d_reg[7];
    float partial_d = 0.0f;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int idx = tid + j * 256;
        if (idx < kDim4) {
            float4 dv = d4[idx];
            if constexpr (NSK > 0) {
                #pragma unroll
                for (int s = 1; s < NSK; ++s) {
                    const float4 ps = d4[idx + static_cast<size_t>(s) * split_stride4];
                    dv.x += ps.x;
                    dv.y += ps.y;
                    dv.z += ps.z;
                    dv.w += ps.w;
                }
            } else {
                for (int s = 1; s < nsk; ++s) {
                    const float4 ps = d4[idx + static_cast<size_t>(s) * split_stride4];
                    dv.x += ps.x;
                    dv.y += ps.y;
                    dv.z += ps.z;
                    dv.w += ps.w;
                }
            }
            d_reg[j] = dv;
            partial_d = fmaf(dv.x, dv.x, partial_d);
            partial_d = fmaf(dv.y, dv.y, partial_d);
            partial_d = fmaf(dv.z, dv.z, partial_d);
            partial_d = fmaf(dv.w, dv.w, partial_d);
        }
    }
    partial_d = wave32_allreduce_sum(partial_d);
    if (lane == 0) wave_sums[wave_id] = partial_d;
    RMS_LDS_BARRIER();

    float total_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_d += wave_sums[w];
    const float inv_rms_d = rsqrtf(total_d / 6656.0f + post_eps);

    __shared__ float4 s_x4[kDim4];
    float partial_x = 0.0f;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int idx = tid + j * 256;
        if (idx < kDim4) {
            float4 xv        = x4[idx];
            const float4 pwv = pw4[idx];
            const float4 dv  = d_reg[j];
            xv.x = fmaf(dv.x * inv_rms_d, pwv.x, xv.x);
            xv.y = fmaf(dv.y * inv_rms_d, pwv.y, xv.y);
            xv.z = fmaf(dv.z * inv_rms_d, pwv.z, xv.z);
            xv.w = fmaf(dv.w * inv_rms_d, pwv.w, xv.w);
            x4[idx]   = xv;
            s_x4[idx] = xv;
            partial_x = fmaf(xv.x, xv.x, partial_x);
            partial_x = fmaf(xv.y, xv.y, partial_x);
            partial_x = fmaf(xv.z, xv.z, partial_x);
            partial_x = fmaf(xv.w, xv.w, partial_x);
        }
    }
    if (next_weight == nullptr || norm_out_i8 == nullptr || norm_out_scales == nullptr) return;

    partial_x = wave32_allreduce_sum(partial_x);
    RMS_LDS_BARRIER();
    if (lane == 0) wave_sums[wave_id] = partial_x;
    RMS_LDS_BARRIER();

    float total_x = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_x += wave_sums[w];
    const float inv_rms_x = rsqrtf(total_x / 6656.0f + next_eps);

    const float4* nw4 = reinterpret_cast<const float4*>(next_weight);
    constexpr int n_blk = 26;
    uint2* out_u2 = reinterpret_cast<uint2*>(norm_out_i8 + static_cast<size_t>(row) * 6656);
    float* out_sc = norm_out_scales + static_cast<size_t>(row) * n_blk;
    float* out_s16 = norm_out_sum16 ? (norm_out_sum16 + static_cast<size_t>(row) * (n_blk * 16)) : nullptr;

    for (int blk = wave_id; blk < n_blk; blk += 8) {
        const int base4 = blk * 64 + lane * 2;
        const float4 x0  = s_x4[base4];
        const float4 x1  = s_x4[base4 + 1];
        const float4 nw0 = nw4[base4];
        const float4 nw1 = nw4[base4 + 1];
        float v[8];
        v[0] = x0.x * inv_rms_x * nw0.x;
        v[1] = x0.y * inv_rms_x * nw0.y;
        v[2] = x0.z * inv_rms_x * nw0.z;
        v[3] = x0.w * inv_rms_x * nw0.w;
        v[4] = x1.x * inv_rms_x * nw1.x;
        v[5] = x1.y * inv_rms_x * nw1.y;
        v[6] = x1.z * inv_rms_x * nw1.z;
        v[7] = x1.w * inv_rms_x * nw1.w;

        if (out_s16 != nullptr) {
            const float s8 = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
            const float s16 = s8 + __shfl_xor(s8, 1);
            if ((lane & 1) == 0) out_s16[blk * 16 + (lane >> 1)] = s16;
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
        out_u2[blk * 32 + lane] = pk;
        if (lane == 0) out_sc[blk] = scale;
    }
}

extern "C" {

int32_t my_hip_post_norm_add_rms_norm_splitk_eps_to_i8_blk256(
    float*       x,
    const float* delta_parts,
    const float* post_weight,
    const float* next_weight,
    int8_t*      norm_out_i8,
    float*       norm_out_scales,
    float*       norm_out_sum16,
    int32_t      n_rows,
    int32_t      dim,
    int32_t      nsk,
    float        post_eps,
    float        next_eps,
    void*        stream
) {
    if (n_rows <= 0 || dim != 6656 || nsk < 1) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    switch (nsk) {
        case 1:
            hipLaunchKernelGGL(
                (post_norm_add_rms_norm_splitk_to_i8_blk256_6656_kernel<1>),
                dim3(n_rows), dim3(256), 0, st,
                x, delta_parts, post_weight, next_weight, norm_out_i8, norm_out_scales, norm_out_sum16, n_rows, nsk, post_eps, next_eps
            );
            break;
        case 3:
            hipLaunchKernelGGL(
                (post_norm_add_rms_norm_splitk_to_i8_blk256_6656_kernel<3>),
                dim3(n_rows), dim3(256), 0, st,
                x, delta_parts, post_weight, next_weight, norm_out_i8, norm_out_scales, norm_out_sum16, n_rows, nsk, post_eps, next_eps
            );
            break;
        case 8:
            hipLaunchKernelGGL(
                (post_norm_add_rms_norm_splitk_to_i8_blk256_6656_kernel<8>),
                dim3(n_rows), dim3(256), 0, st,
                x, delta_parts, post_weight, next_weight, norm_out_i8, norm_out_scales, norm_out_sum16, n_rows, nsk, post_eps, next_eps
            );
            break;
        default:
            hipLaunchKernelGGL(
                (post_norm_add_rms_norm_splitk_to_i8_blk256_6656_kernel<0>),
                dim3(n_rows), dim3(256), 0, st,
                x, delta_parts, post_weight, next_weight, norm_out_i8, norm_out_scales, norm_out_sum16, n_rows, nsk, post_eps, next_eps
            );
            break;
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_post_norm_add_rms_norm_eps_to_i8_blk256(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    int8_t*      norm_out_i8,
    float*       norm_out_scales,
    float*       norm_out_sum16,
    int32_t      n_rows,
    int32_t      dim,
    float        post_eps,
    float        next_eps,
    void*        stream
) {
    if (n_rows <= 0 || dim <= 0 || (dim & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        post_norm_add_rms_norm_to_i8_blk256_kernel,
        dim3(n_rows), dim3(256), 0, static_cast<hipStream_t>(stream),
        x, delta, post_weight, next_weight, norm_out_i8, norm_out_scales, norm_out_sum16, n_rows, dim, post_eps, next_eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
