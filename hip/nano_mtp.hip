// MXFP4 expert matrix-vector kernels for the NemoChonk MTP draft block.
//
// MTP experts are stored as GGML MXFP4 (type 39): one E8M0 byte followed by
// 16 bytes of packed E2M1 nibbles per 32-element block.  The table below is
// the doubled E2M1 table used by llama.cpp and the scale conversion is the
// matching half-scale E8M0 conversion, so value = table[nibble] * scale.
#include "kernels.h"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __constant__ signed char k_mtp_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __forceinline__ float mtp_relu_sqr(float x) {
    // Matches NemoChonk main/shared-expert activation: relu(16 * tanh(x / 16))^2.
    const float y = 16.0f * tanhf(x * 0.0625f);
    const float r = y > 0.0f ? y : 0.0f;
    return r * r;
}

__device__ __forceinline__ float mtp_e8m0_half(unsigned char e) {
    uint32_t bits;
    if (e < 2) {
        bits = 0x00200000u << e;
    } else {
        bits = static_cast<uint32_t>(e - 1) << 23;
    }
    return __uint_as_float(bits);
}

// One warp computes one output row of one expert.  `table[id]` points at the
// expert's first row; every row consists of n_blocks 17-byte MXFP4 blocks.
__global__ __launch_bounds__(256) void nano_mtp_mxfp4_dot_kernel(
    const float* __restrict__ x,
    const uint64_t* __restrict__ table,
    const uint32_t* __restrict__ ids,
    float* __restrict__ out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t relu_sqr,
    int32_t x_expert_stride
) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t expert = blockIdx.y;
    if (expert >= used || warp >= rows) {
        return;
    }
    const uint64_t base = table[ids[expert]];
    const unsigned char* wrow =
        reinterpret_cast<const unsigned char*>(base) +
        static_cast<size_t>(warp) * static_cast<size_t>(n_blocks) * 17u;

    float sum = 0.0f;
    for (int32_t b = lane; b < n_blocks; b += 32) {
        const unsigned char* blk = wrow + static_cast<size_t>(b) * 17u;
        const float d = mtp_e8m0_half(blk[0]);
        const float* xb = x +
            static_cast<size_t>(expert) * static_cast<size_t>(x_expert_stride) +
            static_cast<size_t>(b) * 32u;
        float s = 0.0f;
        for (int32_t j = 0; j < 16; ++j) {
            const unsigned char q = blk[1 + j];
            s += static_cast<float>(k_mtp_fp4[q & 0x0f]) * xb[j];
            s += static_cast<float>(k_mtp_fp4[q >> 4]) * xb[16 + j];
        }
        sum += s * d;
    }
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down(sum, offset);
    }
    if (lane == 0) {
        if (relu_sqr != 0) {
            sum = mtp_relu_sqr(sum);
        }
        out[static_cast<size_t>(expert) * static_cast<size_t>(rows) +
            static_cast<size_t>(warp)] = sum;
    }
}

__global__ void nano_mtp_combine_weights_kernel(
    const float* __restrict__ probs,
    float* __restrict__ weights,
    int32_t used,
    int32_t do_norm,
    float scale
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    float sum = 0.0f;
    if (do_norm) {
        for (int32_t i = 0; i < used; ++i) {
            sum += probs[i];
        }
    }
    const float denom = (do_norm && sum > 0.0f) ? sum : 1.0f;
    for (int32_t i = 0; i < used; ++i) {
        weights[i] = (probs[i] / denom) * scale;
    }
}

__global__ void __launch_bounds__(256) nano_mtp_argmax_top2_kernel(
    const float* __restrict__ logits,
    int32_t n,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_margin
) {
    __shared__ float s_v1[256];
    __shared__ int32_t s_i1[256];
    __shared__ float s_v2[256];

    const int32_t tid = threadIdx.x;
    float v1 = -INFINITY;
    int32_t i1 = 0;
    float v2 = -INFINITY;
    for (int32_t i = tid; i < n; i += 256) {
        const float v = logits[i];
        if (v > v1 || (v == v1 && i < i1)) {
            v2 = v1;
            v1 = v;
            i1 = i;
        } else if (v > v2) {
            v2 = v;
        }
    }
    s_v1[tid] = v1;
    s_i1[tid] = i1;
    s_v2[tid] = v2;
    __syncthreads();

    for (int32_t stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov1 = s_v1[tid + stride];
            const int32_t oi1 = s_i1[tid + stride];
            const float ov2 = s_v2[tid + stride];
            if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
                v2 = fmaxf(v1, ov2);
                v1 = ov1;
                i1 = oi1;
            } else {
                v2 = fmaxf(v2, ov1);
            }
            s_v1[tid] = v1;
            s_i1[tid] = i1;
            s_v2[tid] = v2;
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_id[0] = i1;
        out_margin[0] = (n >= 2 && isfinite(v1) && isfinite(v2)) ? (v1 - v2) : 0.0f;
    }
}

extern "C" {

int32_t my_hip_nano_mtp_mxfp4_expert_dot_f32(
    const float* x,
    const uint64_t* table,
    const uint32_t* ids,
    float* out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t relu_sqr,
    int32_t x_expert_stride,
    void* stream
) {
    if (x == nullptr || table == nullptr || ids == nullptr || out == nullptr ||
        used <= 0 || rows <= 0 || n_blocks <= 0 || x_expert_stride < 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((rows + 7) / 8, used);
    hipLaunchKernelGGL(
        nano_mtp_mxfp4_dot_kernel,
        grid,
        block,
        0,
        static_cast<hipStream_t>(stream),
        x,
        table,
        ids,
        out,
        used,
        rows,
        n_blocks,
        relu_sqr,
        x_expert_stride
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_mtp_combine_weights_f32(
    const float* probs,
    float* weights,
    int32_t used,
    int32_t do_norm,
    float scale,
    void* stream
) {
    if (probs == nullptr || weights == nullptr || used <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_mtp_combine_weights_kernel,
        dim3(1),
        dim3(1),
        0,
        static_cast<hipStream_t>(stream),
        probs,
        weights,
        used,
        do_norm,
        scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_mtp_argmax_top2_f32(
    const float* logits,
    int32_t n,
    int32_t* out_id,
    float* out_margin,
    void* stream
) {
    if (logits == nullptr || out_id == nullptr || out_margin == nullptr || n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_mtp_argmax_top2_kernel,
        dim3(1),
        dim3(256),
        0,
        static_cast<hipStream_t>(stream),
        logits,
        n,
        out_id,
        out_margin
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
