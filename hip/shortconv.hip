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

// kTaps is the filter length when it is known at compile time (0: use
// l_cache).  The known lengths issue every load of a channel before the first
// one is used, so a channel waits for memory once instead of once per tap.
template <int kTaps>
__global__ void __launch_bounds__(256) shortconv_step_f32_kernel(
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

    const int taps   = kTaps > 0 ? kTaps : l_cache;
    const int d_conv = taps - 1;
    const float b  = bcx[ch];
    const float c  = bcx[n_embd + ch];
    const float x  = bcx[2 * n_embd + ch];
    const float* w = conv_weight + static_cast<size_t>(ch) * taps;
    float*      st = state + static_cast<size_t>(ch) * d_conv;

    if constexpr (kTaps > 0) {
        float past[kTaps];
        float wv[kTaps];
#pragma unroll
        for (int k = 0; k < kTaps; ++k) {
            wv[k] = w[k];
            past[k] = k < kTaps - 1 ? st[k] : 0.0f;
        }
        past[kTaps - 1] = b * x;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < kTaps; ++k) {
            acc = fmaf(past[k], wv[k], acc);
        }
#pragma unroll
        for (int k = 0; k < kTaps - 1; ++k) {
            st[k] = past[k + 1];
        }
        out[ch] = c * acc;
    } else {
        const float bx = b * x;
        float acc = 0.0f;
        for (int k = 0; k < d_conv; ++k) {
            const float s = st[k];
            acc = fmaf(s, w[k], acc);
            if (k > 0) {
                st[k - 1] = s;
            }
        }
        acc = fmaf(bx, w[d_conv], acc);
        st[d_conv - 1] = bx;
        out[ch] = c * acc;
    }
}

constexpr int kMaxTaps = 17;

template <int kTaps>
__global__ void __launch_bounds__(256) shortconv_batch_parallel_f32_kernel(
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

    const int taps          = kTaps > 0 ? kTaps : l_cache;
    const int d_conv        = taps - 1;
    const size_t bcx_stride = static_cast<size_t>(3) * n_embd;
    const float* w          = conv_weight + static_cast<size_t>(ch) * taps;
    const float* st         = state + static_cast<size_t>(ch) * d_conv;

    float acc = 0.0f;
    float c;
    if constexpr (kTaps > 0) {
        // Both sources are read at a clamped place and the right one is kept.
        float past[kTaps];
        float bv[kTaps];
        float xv[kTaps];
        float wv[kTaps];
#pragma unroll
        for (int k = 0; k < kTaps; ++k) {
            const int u = t - d_conv + k;
            const float* row = bcx + static_cast<size_t>(u < 0 ? 0 : u) * bcx_stride + ch;
            bv[k] = row[0];
            xv[k] = row[2 * n_embd];
            past[k] = k < kTaps - 1 ? st[u < 0 ? d_conv + u : 0] : 0.0f;
            wv[k] = w[k];
        }
        c = bcx[static_cast<size_t>(t) * bcx_stride + n_embd + ch];
#pragma unroll
        for (int k = 0; k < kTaps; ++k) {
            const float bx = t - d_conv + k < 0 ? past[k] : bv[k] * xv[k];
            acc = fmaf(bx, wv[k], acc);
        }
    } else {
        for (int k = 0; k < taps; ++k) {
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
        c = bcx[static_cast<size_t>(t) * bcx_stride + n_embd + ch];
    }
    out[static_cast<size_t>(t) * n_embd + ch] = c * acc;
}

template <int kTaps>
__global__ void __launch_bounds__(256) shortconv_state_update_f32_kernel(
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

    const int taps          = kTaps > 0 ? kTaps : l_cache;
    const int d_conv        = taps - 1;
    const size_t bcx_stride = static_cast<size_t>(3) * n_embd;
    float* st               = state + static_cast<size_t>(ch) * d_conv;

    float next_st[kTaps > 0 ? kTaps : kMaxTaps];
#pragma unroll
    for (int k = 0; k < (kTaps > 0 ? kTaps : kMaxTaps) - 1; ++k) {
        const int u = m - d_conv + k;
        if (k >= d_conv) {
            continue;
        }
        if (u < 0) {
            next_st[k] = st[d_conv + u];
        } else {
            const float* bcx_u = bcx + static_cast<size_t>(u) * bcx_stride;
            next_st[k] = bcx_u[ch] * bcx_u[2 * n_embd + ch];
        }
    }
#pragma unroll
    for (int k = 0; k < (kTaps > 0 ? kTaps : kMaxTaps) - 1; ++k) {
        if (k < d_conv) {
            st[k] = next_st[k];
        }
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
    auto* kernel = l_cache == 3 ? shortconv_step_f32_kernel<3>
                 : l_cache == 4 ? shortconv_step_f32_kernel<4>
                 : l_cache == 7 ? shortconv_step_f32_kernel<7>
                                : shortconv_step_f32_kernel<0>;
    hipLaunchKernelGGL(
        kernel,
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
    auto* kernel = l_cache == 3 ? shortconv_batch_parallel_f32_kernel<3>
                 : l_cache == 4 ? shortconv_batch_parallel_f32_kernel<4>
                 : l_cache == 7 ? shortconv_batch_parallel_f32_kernel<7>
                                : shortconv_batch_parallel_f32_kernel<0>;
    hipLaunchKernelGGL(
        kernel,
        grid_out, block, 0, static_cast<hipStream_t>(stream),
        bcx, conv_weight, state, out, m, n_embd, l_cache
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    const dim3 grid_st((n_embd + block_size - 1) / block_size);
    auto* update = l_cache == 3 ? shortconv_state_update_f32_kernel<3>
                 : l_cache == 4 ? shortconv_state_update_f32_kernel<4>
                 : l_cache == 7 ? shortconv_state_update_f32_kernel<7>
                                : shortconv_state_update_f32_kernel<0>;
    hipLaunchKernelGGL(
        update,
        grid_st, block, 0, static_cast<hipStream_t>(stream),
        bcx, state, m, n_embd, l_cache
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
