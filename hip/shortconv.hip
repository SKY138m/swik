// Fast causal ShortConv1D kernels for RDNA4 (HIP C++).
//
// Single-token decode (`shortconv_step_f32_kernel`): 1 thread per channel.
// Batched prefill (`shortconv_batch_parallel_f32_kernel` + `shortconv_state_update_f32_kernel`):
//   Because ShortConv is a 7-tap causal FIR filter over `bx[t] = B[t] * X[t]`,
//   all `m` tokens are completely independent given the read-only initial `state`!
//   Launching a 2D grid (channels x m) saturates all 56 CUs instead of serializing over m.

#include "kernels.h"

#include <hip/hip_runtime.h>

namespace {

__global__ void shortconv_step_f32_kernel(
    const float* __restrict__ bcx,
    const float* __restrict__ conv_weight,
    float* __restrict__       state,
    float* __restrict__       out,
    int32_t                   n_embd,
    int32_t                   l_cache
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n_embd) {
        return;
    }

    const int d_conv = l_cache - 1;
    const float b  = bcx[ch];
    const float c  = bcx[n_embd + ch];
    const float x  = bcx[2 * n_embd + ch];
    const float bx = b * x;

    const float* w  = conv_weight + static_cast<size_t>(ch) * l_cache;
    float*       st = state + static_cast<size_t>(ch) * d_conv;

    float acc = 0.0f;
    for (int k = 0; k < d_conv; ++k) {
        acc = fmaf(st[k], w[k], acc);
    }
    acc = fmaf(bx, w[d_conv], acc);

    for (int k = 0; k < d_conv - 1; ++k) {
        st[k] = st[k + 1];
    }
    st[d_conv - 1] = bx;

    out[ch] = c * acc;
}

__global__ void shortconv_batch_parallel_f32_kernel(
    const float* __restrict__ bcx,
    const float* __restrict__ conv_weight,
    const float* __restrict__ state,
    float* __restrict__       out,
    int32_t                   m,
    int32_t                   n_embd,
    int32_t                   l_cache
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    if (ch >= n_embd || t >= m) {
        return;
    }

    const int d_conv        = l_cache - 1;
    const size_t bcx_stride = static_cast<size_t>(3) * n_embd;
    const float* w          = conv_weight + static_cast<size_t>(ch) * l_cache;
    const float* st         = state + static_cast<size_t>(ch) * d_conv;

    float acc = 0.0f;
    for (int k = 0; k < l_cache; ++k) {
        const int u = t - d_conv + k;
        float bx_u;
        if (u < 0) {
            bx_u = st[d_conv + u];
        } else {
            const float* bcx_u = bcx + static_cast<size_t>(u) * bcx_stride;
            bx_u = bcx_u[ch] * bcx_u[2 * n_embd + ch];
        }
        acc = fmaf(bx_u, w[k], acc);
    }

    const float c = bcx[static_cast<size_t>(t) * bcx_stride + n_embd + ch];
    out[static_cast<size_t>(t) * n_embd + ch] = c * acc;
}

__global__ void shortconv_state_update_f32_kernel(
    const float* __restrict__ bcx,
    float* __restrict__       state,
    int32_t                   m,
    int32_t                   n_embd,
    int32_t                   l_cache
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n_embd) {
        return;
    }

    const int d_conv        = l_cache - 1;
    const size_t bcx_stride = static_cast<size_t>(3) * n_embd;
    float* st               = state + static_cast<size_t>(ch) * d_conv;

    float next_st[16];
    for (int k = 0; k < d_conv; ++k) {
        const int u = m - d_conv + k;
        if (u < 0) {
            next_st[k] = st[d_conv + u];
        } else {
            const float* bcx_u = bcx + static_cast<size_t>(u) * bcx_stride;
            next_st[k] = bcx_u[ch] * bcx_u[2 * n_embd + ch];
        }
    }
    for (int k = 0; k < d_conv; ++k) {
        st[k] = next_st[k];
    }
}

} // namespace

extern "C" {

int32_t my_hip_shortconv_step_f32(
    const float* bcx,
    const float* conv_weight,
    float*       state,
    float*       out,
    int32_t      n_embd,
    int32_t      l_cache,
    void*        stream
) {
    if (n_embd <= 0 || l_cache <= 1) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((n_embd + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        shortconv_step_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        bcx, conv_weight, state, out, n_embd, l_cache
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_shortconv_batch_f32(
    const float* bcx,
    const float* conv_weight,
    float*       state,
    float*       out,
    int32_t      m,
    int32_t      n_embd,
    int32_t      l_cache,
    void*        stream
) {
    if (m <= 0 || n_embd <= 0 || l_cache <= 1 || l_cache > 17) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid_out((n_embd + block_size - 1) / block_size, m);
    hipLaunchKernelGGL(
        shortconv_batch_parallel_f32_kernel,
        grid_out, block, 0, static_cast<hipStream_t>(stream),
        bcx, conv_weight, state, out, m, n_embd, l_cache
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    const dim3 grid_st((n_embd + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        shortconv_state_update_f32_kernel,
        grid_st, block, 0, static_cast<hipStream_t>(stream),
        bcx, state, m, n_embd, l_cache
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
