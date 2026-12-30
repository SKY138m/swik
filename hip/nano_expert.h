// Row loop of the routed experts (nano_expert.hip), shared with the kernels
// that continue with the finished rows in the same launch.
//
// Turns floating-point contraction off for the rest of the file: the block
// products are the reference's separate multiplications and additions.
#pragma once

#include "quant_sb32.h"

#pragma clang fp contract(off)

namespace sb32 {

constexpr int kQ8KBytes = 260; // f32 scale + 256 signed bytes

__device__ __forceinline__ void expert_barrier() {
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

// Plain operators: the header's __fmul_rn / __fadd_rn are inlined without this
// file's contract(off) and would be fused into an FMA.
__device__ __forceinline__ float mul(float a, float b) { return a * b; }
__device__ __forceinline__ float add(float a, float b) { return a + b; }

constexpr float final_scale(int32_t qt) {
    return (qt == kIQ2_XXS || qt == kIQ2_XS || qt == kIQ2_S) ? 0.125f
         : qt == kIQ3_XXS ? 0.25f : 1.0f;
}

// One pass over `R` rows of one expert for up to MT activation rows.
template <int QT, int MT, int R, class Store>
__device__ __forceinline__ void expert_rows_to(
    const Store&                store, // store(t, row, value)
    const uint8_t* __restrict__ matrix,
    const uint8_t* const*       q8,    // MT activation rows
    int count, int n, int n_blocks, int row0, int rows,
    const uint64_t* lut
) {
    constexpr int kBytes = block_bytes(QT);
    const int lane = threadIdx.x & 31;
    const int sb = lane >> 3, i = lane & 7;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * kBytes;

    for (int r0 = row0; r0 < row0 + rows && r0 < n; r0 += R) {
        const uint8_t* b[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = r0 + r < n ? r0 + r : n - 1;
            b[r] = matrix + static_cast<size_t>(row) * row_bytes;
        }
        float acc[R][MT];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
        }
        for (int ib0 = 0; ib0 < n_blocks; ib0 += 4) {
            const int ib = ib0 + sb;
            const bool live = ib < n_blocks;
            // Lanes past the last block read block ib0 again; their value is
            // never added.
            const int at = live ? ib : ib0;
            Weights32 ww[R];
#pragma unroll
            for (int r = 0; r < R; ++r) ww[r] = decode<QT>(b[r] + at * kBytes, i, lut);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= count) continue;
                const uint8_t* qb = q8[t] + at * kQ8KBytes;
                const float dx = rd<float>(qb);
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(qb + 4 + 32 * i);
                uint4 xa, xc;
                __builtin_memcpy(&xa, xp, 16);
                __builtin_memcpy(&xc, xp + 4, 16);
                const int32_t x[8] = {
                    static_cast<int32_t>(xa.x), static_cast<int32_t>(xa.y),
                    static_cast<int32_t>(xa.z), static_cast<int32_t>(xa.w),
                    static_cast<int32_t>(xc.x), static_cast<int32_t>(xc.y),
                    static_cast<int32_t>(xc.z), static_cast<int32_t>(xc.w)};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int32_t part = dot32<QT>(ww[r], x);
                    if constexpr (!two_scales(QT)) part = mul24s(part, ww[r].l0);
                    const int32_t sum = sum8(part);
                    const float d = mul(ww[r].d, dx);
                    float v;
                    if constexpr (QT == kIQ1_M) {
                        // 8 * sum(g * q) + sum(+-q) is below 2^24, so this is
                        // the same value as the reference's two-term sum.
                        v = mul(d, mul(static_cast<float>(sum), 0.125f));
                    } else {
                        v = mul(d, static_cast<float>(sum));
                    }
                    // Lanes 0, 8, 16, 24 hold blocks ib0 .. ib0 + 3.
                    float a = add(acc[r][t], lane_value(v, 0));
                    if (ib0 + 1 < n_blocks) a = add(a, lane_value(v, 8));
                    if (ib0 + 2 < n_blocks) a = add(a, lane_value(v, 16));
                    if (ib0 + 3 < n_blocks) a = add(a, lane_value(v, 24));
                    acc[r][t] = a;
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= count) continue;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r0 + r < n) store(t, r0 + r, mul(acc[r][t], final_scale(QT)));
                }
            }
        }
    }
}

// The same for rows of three blocks (the up matrices, d = 768).  One row at a
// time would leave the last eight lanes of every wave without a block, so four
// rows share three steps: step p of lane group g holds block (4 p + g) % 3 of
// row (4 p + g) / 3.  K such sets of rows are in flight at once.
template <int QT, int MT, int K, class Store>
__device__ __forceinline__ void expert_rows3_to(
    const Store&                store, // store(t, row, value)
    const uint8_t* __restrict__ matrix,
    const uint8_t* const*       q8,
    int count, int n, int row0, int rows,
    const uint64_t* lut
) {
    constexpr int kBytes = block_bytes(QT);
    // Few tokens: a lane reads its activations once and keeps them.
    constexpr bool kKeep = MT <= 2;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3, i = lane & 7;

    struct Act {
        int32_t x[8];
        float   dx;
    };
    const auto load = [&](Act& a, int t, int p) {
        const uint8_t* qb = q8[t] + (4 * p + g) % 3 * kQ8KBytes;
        a.dx = rd<float>(qb);
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(qb + 4 + 32 * i);
        __builtin_memcpy(a.x, xp, 16);
        __builtin_memcpy(a.x + 4, xp + 4, 16);
    };
    Act kept[kKeep ? MT : 1][3];
    if constexpr (kKeep) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
#pragma unroll
            for (int p = 0; p < 3; ++p) load(kept[t][p], t < count ? t : 0, p);
        }
    }

    for (int r0 = row0; r0 < row0 + rows && r0 < n; r0 += 4 * K) {
        Weights32 ww[K][3];
#pragma unroll
        for (int k = 0; k < K; ++k) {
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int at = 4 * p + g;
                const int row = r0 + 4 * k + at / 3;
                ww[k][p] = decode<QT>(
                    matrix + static_cast<size_t>(3 * (row < n ? row : n - 1) + at % 3) * kBytes,
                    i, lut);
            }
        }
        // Rolled for many tokens: unrolled, the loads of every token are hoisted
        // together and take over 200 VGPRs, where 96 still allow 16 waves.
#pragma unroll(kKeep ? MT : 1)
        for (int t = 0; t < (kKeep ? MT : count); ++t) {
            if (t >= count) continue;
            float v[K][3];
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                Act a;
                if constexpr (kKeep) a = kept[t][p];
                else load(a, t, p);
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    int32_t part = dot32<QT>(ww[k][p], a.x);
                    if constexpr (!two_scales(QT)) part = mul24s(part, ww[k][p].l0);
                    const float sum = static_cast<float>(sum8(part));
                    const float d = mul(ww[k][p].d, a.dx);
                    v[k][p] = QT == kIQ1_M ? mul(d, mul(sum, 0.125f)) : mul(d, sum);
                }
            }
#pragma unroll
            for (int k = 0; k < K; ++k) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float a = 0.0f;
#pragma unroll
                    for (int b = 3 * r; b < 3 * r + 3; ++b) a = add(a, lane_value(v[k][b / 4], b % 4 * 8));
                    const int row = r0 + 4 * k + r;
                    if (lane == 0 && row < n) store(t, row, mul(a, final_scale(QT)));
                }
            }
        }
    }
}

} // namespace sb32
