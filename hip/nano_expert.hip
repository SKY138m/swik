// Routed-expert GEMV with the exact Q8_K arithmetic of the CPU reference.
//
// Same results, bit for bit, as nano_moe_expert_dot_warp_kernel and
// nano_moe_expert_dot_grouped_kernel, with a different work split: a lane owns
// 32 weights and a wave four superblocks, so an up row (3 blocks) needs one
// VRAM round trip instead of three and a down row (16 blocks) four instead of
// sixteen.  The per-block sums are integers, so splitting them differently
// changes nothing; the floats are still added in block order.

#include "quant_sb32.h"

#pragma clang fp contract(off)

namespace {

using namespace sb32;

constexpr int kQ8KBytes = 260; // f32 scale + 256 signed bytes
constexpr int kMaxTokens = 8;

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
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
template <int QT, int MT, int R>
__device__ __forceinline__ void expert_rows(
    const uint8_t* __restrict__ matrix,
    const uint8_t* const*       q8,    // MT activation rows
    float* const*               out,   // MT outputs of `n` floats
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
                    if (r0 + r < n) out[t][r0 + r] = mul(acc[r][t], final_scale(QT));
                }
            }
        }
    }
}

__device__ __forceinline__ void zero_rows(float* out, int n, int row0, int rows) {
    if ((threadIdx.x & 31) != 0) return;
    for (int r = row0; r < row0 + rows && r < n; ++r) out[r] = 0.0f;
}

// One token: block y runs the y-th selected expert.
template <int QT, int R>
__global__ void __launch_bounds__(256) nano_expert_kernel(
    const uint8_t* __restrict__  q8_blocks,
    const uint64_t* __restrict__ table,
    const uint32_t* __restrict__ ids,
    float* __restrict__          out,
    int32_t                      n,
    int32_t                      n_blocks,
    int32_t                      down_offset,
    int32_t                      q8_stride_blocks,
    uint64_t                     choice_mask,
    int32_t                      rows_per_wave
) {
    __shared__ uint64_t s_lut[lut_bytes(QT) / 8];
    const int choice = blockIdx.y;
    if (((choice_mask >> choice) & 1ull) == 0ull) return;
    fill_lut(QT, s_lut);
    lds_barrier();

    const int row0 = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * rows_per_wave;
    if (row0 >= n) return;
    const int packed = __popcll(choice_mask & ((1ull << choice) - 1ull));
    float* o = out + static_cast<size_t>(packed) * n;
    const uint64_t base = table[ids[choice]];
    if (base == 0) {
        zero_rows(o, n, row0, rows_per_wave);
        return;
    }
    const uint8_t* q8 = q8_blocks +
        static_cast<size_t>(packed) * static_cast<size_t>(q8_stride_blocks) * kQ8KBytes;
    expert_rows<QT, 1, R>(
        reinterpret_cast<const uint8_t*>(base) + down_offset, &q8, &o, 1, n, n_blocks,
        row0, rows_per_wave, s_lut);
}

// Verify batch: block y runs one unique expert for every token that chose it.
template <int QT, int R>
__global__ void __launch_bounds__(256) nano_expert_grouped_kernel(
    const uint8_t* __restrict__  q8_blocks,
    const uint64_t* __restrict__ table,
    const uint32_t* __restrict__ group_expert_ids,
    const uint32_t* __restrict__ group_offsets,
    const uint32_t* __restrict__ group_counts,
    const uint32_t* __restrict__ item_q8_row,
    const uint32_t* __restrict__ item_out_slot,
    float* __restrict__          out,
    int32_t                      n,
    int32_t                      n_blocks,
    int32_t                      down_offset,
    int32_t                      rows_per_wave
) {
    __shared__ uint64_t s_lut[lut_bytes(QT) / 8];
    fill_lut(QT, s_lut);
    lds_barrier();

    const int row0 = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * rows_per_wave;
    if (row0 >= n) return;
    const int group = blockIdx.y;
    const int total = static_cast<int>(group_counts[group]);
    const uint32_t off0 = group_offsets[group];
    const uint64_t base = table[group_expert_ids[group]];
    const size_t q8_stride = static_cast<size_t>(n_blocks) * kQ8KBytes;
    const uint8_t* matrix = reinterpret_cast<const uint8_t*>(base) + down_offset;

    for (int first = 0; first < total; first += kMaxTokens) {
        const int count = total - first < kMaxTokens ? total - first : kMaxTokens;
        const uint8_t* q8[kMaxTokens];
        float* o[kMaxTokens];
#pragma unroll
        for (int c = 0; c < kMaxTokens; ++c) {
            const uint32_t at = off0 + static_cast<uint32_t>(first + (c < count ? c : 0));
            q8[c] = q8_blocks + static_cast<size_t>(item_q8_row[at]) * q8_stride;
            o[c] = out + static_cast<size_t>(item_out_slot[at]) * n;
        }
        if (base == 0) {
            for (int c = 0; c < count; ++c) zero_rows(o[c], n, row0, rows_per_wave);
        } else if (count == 1) {
            expert_rows<QT, 1, R>(matrix, q8, o, 1, n, n_blocks, row0, rows_per_wave, s_lut);
        } else if (count == 2) {
            expert_rows<QT, 2, R>(matrix, q8, o, 2, n, n_blocks, row0, rows_per_wave, s_lut);
        } else if (count <= 4) {
            expert_rows<QT, 4, 1>(matrix, q8, o, count, n, n_blocks, row0, rows_per_wave, s_lut);
        } else {
            expert_rows<QT, 8, 1>(matrix, q8, o, count, n, n_blocks, row0, rows_per_wave, s_lut);
        }
    }
}

// Short rows (the 3-block up matrices) decode two rows per round trip.
int rows_together(int n_blocks) { return n_blocks <= 4 ? 2 : 1; }

int pick_rows_per_wave(int64_t rows, int together) {
    int r = together;
    while (r < 8 && rows / (2 * r) >= 5120) r *= 2;
    return r;
}

} // namespace

#define SWIK_EXPERT_TYPES(X) \
    X(kIQ2_XXS) X(kIQ2_XS) X(kIQ2_S) X(kIQ3_XXS) X(kIQ3_S) X(kIQ1_M)

extern "C" {

// Experts whose bit is set in `choice_mask`; outputs and activation rows are
// packed in choice order.  `q8_stride_blocks` 0 shares one activation row.
int32_t my_hip_nano_expert_f32(
    const uint8_t*  q8_blocks,
    const uint64_t* table,
    const uint32_t* ids,
    float*          out,
    int32_t         used,
    int32_t         rows,
    int32_t         n_blocks,
    int32_t         weight_type,
    int32_t         down_offset,
    int32_t         q8_stride_blocks,
    uint64_t        choice_mask,
    void*           stream
) {
    if (q8_blocks == nullptr || table == nullptr || ids == nullptr || out == nullptr ||
        used <= 0 || used > 64 || rows <= 0 || n_blocks <= 0 || down_offset < 0 ||
        q8_stride_blocks < 0 || choice_mask == 0ull) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int R = rows_together(n_blocks);
    const int rpw = pick_rows_per_wave(static_cast<int64_t>(rows) * __builtin_popcountll(choice_mask), R);
    const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw), used);
    const dim3 block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (weight_type) {
#define X(QT) case QT: \
        if (R == 2) hipLaunchKernelGGL((nano_expert_kernel<QT, 2>), grid, block, 0, s, q8_blocks, table, ids, out, rows, n_blocks, down_offset, q8_stride_blocks, choice_mask, rpw); \
        else hipLaunchKernelGGL((nano_expert_kernel<QT, 1>), grid, block, 0, s, q8_blocks, table, ids, out, rows, n_blocks, down_offset, q8_stride_blocks, choice_mask, rpw); \
        break;
        SWIK_EXPERT_TYPES(X)
#undef X
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_expert_grouped_f32(
    const uint8_t*  q8_blocks,
    const uint64_t* table,
    const uint32_t* group_expert_ids,
    const uint32_t* group_offsets,
    const uint32_t* group_counts,
    const uint32_t* item_q8_row,
    const uint32_t* item_out_slot,
    float*          out,
    int32_t         n_groups,
    int32_t         rows,
    int32_t         n_blocks,
    int32_t         weight_type,
    int32_t         block_bytes_arg,
    int32_t         down_offset,
    void*           stream
) {
    if (q8_blocks == nullptr || table == nullptr || group_expert_ids == nullptr ||
        group_offsets == nullptr || group_counts == nullptr || item_q8_row == nullptr ||
        item_out_slot == nullptr || out == nullptr || n_groups <= 0 || rows <= 0 ||
        n_blocks <= 0 || down_offset < 0 || block_bytes(weight_type) != block_bytes_arg) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int R = rows_together(n_blocks);
    const int rpw = pick_rows_per_wave(static_cast<int64_t>(rows) * n_groups, R);
    const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw), n_groups);
    const dim3 block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (weight_type) {
#define X(QT) case QT: \
        if (R == 2) hipLaunchKernelGGL((nano_expert_grouped_kernel<QT, 2>), grid, block, 0, s, q8_blocks, table, group_expert_ids, group_offsets, group_counts, item_q8_row, item_out_slot, out, rows, n_blocks, down_offset, rpw); \
        else hipLaunchKernelGGL((nano_expert_grouped_kernel<QT, 1>), grid, block, 0, s, q8_blocks, table, group_expert_ids, group_offsets, group_counts, item_q8_row, item_out_slot, out, rows, n_blocks, down_offset, rpw); \
        break;
        SWIK_EXPERT_TYPES(X)
#undef X
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
