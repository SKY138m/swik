// Row loop of the quantized matrix x Q8_1 products (quant_gemv.hip), shared
// with the kernels that continue with the finished rows in the same launch.
#pragma once

#include "quant_sb32.h"

namespace sb32 {

// Exchange through LDS only: __syncthreads() would also wait for global loads
// and empty the L0 cache.
__device__ __forceinline__ void gemv_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
#if defined(SB32_GFX12_ASM)
    // Some LLVM versions let the barrier pass while LDS stores are still on
    // their way when the fence is local only.
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
#endif
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Compute rows [row0, row0 + rows) for tokens [m0, m0 + m_rem).  R rows are
// decoded together so that wide batches read each activation block once per R
// rows.
template <int QT, int MT, int R, class Store>
__device__ __forceinline__ void gemv_rows_to(
    const Store&                store, // store(t, row, value), t from 0
    const Q81* __restrict__     x,
    const uint8_t* __restrict__ w,
    int m0, int m_rem, int n, int k, int row0, int rows,
    const uint64_t* lut
) {
    constexpr int kSubs = block_subs(QT);
    constexpr int kBytes = block_bytes(QT);
    const int lane = threadIdx.x & 31;
    const int subs = k >> 5;
    const int steps = (subs + 31) >> 5;
    const size_t row_bytes = static_cast<size_t>(subs / kSubs) * kBytes;
    const int i = lane % kSubs;
    const int first_block = lane / kSubs;

    for (int r0 = row0; r0 < row0 + rows && r0 < n; r0 += R) {
        const uint8_t* b[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = r0 + r < n ? r0 + r : n - 1;
            b[r] = w + static_cast<size_t>(row) * row_bytes + first_block * kBytes;
        }
        float acc[R][MT];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
        }
        const auto step = [&](int s) __attribute__((always_inline)) {
            Weights32 ww[R];
#pragma unroll
            for (int r = 0; r < R; ++r) ww[r] = decode<QT>(b[r], i, lut);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < m_rem) {
                    const Q81 xb = load_x(x + static_cast<size_t>(m0 + t) * subs + 32 * s + lane);
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r][t] = accumulate<QT>(ww[r], xb, acc[r][t]);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) b[r] += (32 / kSubs) * kBytes;
        };
        if constexpr (MT <= 4) {
            // Only the last step can leave lanes idle: the others need no test.
            const int full = subs >> 5;
            for (int s = 0; s < full; ++s) step(s);
            if (32 * full + lane < subs) step(full);
        } else {
            // One copy of the wide step keeps the kernel small.
            for (int s = 0; s < steps; ++s) {
                if (32 * s + lane < subs) step(s);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < m_rem) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float sum = sum32(acc[r][t]);
                    if (lane == 0 && r0 + r < n) {
                        store(t, r0 + r, sum);
                    }
                }
            }
        }
    }
}

} // namespace sb32
