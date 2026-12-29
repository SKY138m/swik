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

} // extern "C"
