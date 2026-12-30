// Routed-expert GEMV with the exact Q8_K arithmetic of the CPU reference.
//
// Same results, bit for bit, as nano_moe_expert_dot_warp_kernel and
// nano_moe_expert_dot_grouped_kernel, with a different work split: a lane owns
// 32 weights and a wave four superblocks, so an up row (3 blocks) needs one
// VRAM round trip instead of three and a down row (16 blocks) four instead of
// sixteen.  The per-block sums are integers, so splitting them differently
// changes nothing; the floats are still added in block order.

#include "nano_expert.h"

#include "launch.h"

namespace {

using namespace sb32;

constexpr int kMaxTokens = 8;

// Rows of one expert for up to MT activation rows into MT outputs of n floats.
// kThree: rows of three blocks (the up matrices, d = 768).
template <int QT, int MT, bool kThree>
__device__ __forceinline__ void expert_rows(
    const uint8_t* __restrict__ matrix, const uint8_t* const* q8, float* const* out,
    int count, int n, int n_blocks, int row0, int rows, const uint64_t* lut
) {
    const auto store = [=](int t, int row, float v) { out[t][row] = v; };
    if constexpr (kThree) {
        expert_rows3_to<QT, MT, 1>(store, matrix, q8, count, n, row0, rows, lut);
    } else {
        expert_rows_to<QT, MT, 1>(store, matrix, q8, count, n, n_blocks, row0, rows, lut);
    }
}

__device__ __forceinline__ void zero_rows(float* out, int n, int row0, int rows) {
    if ((threadIdx.x & 31) != 0) return;
    for (int r = row0; r < row0 + rows && r < n; ++r) out[r] = 0.0f;
}

// One token: block y runs the y-th expert whose bit is set in `choice_mask`.
template <int QT, bool kThree>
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
    const int packed = blockIdx.y;
    uint64_t rest = choice_mask;
    for (int c = 0; c < packed; ++c) rest &= rest - 1ull;
    const int choice = __builtin_ctzll(rest);
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * rows_per_wave;
    float* o = out + static_cast<size_t>(packed) * n;
    const uint64_t base = table[ids[choice]];
    if (base == 0) {
        zero_rows(o, n, row0, rows_per_wave);
        return;
    }
    fill_lut(QT, s_lut);
    expert_barrier();
    if (row0 >= n) return;
    const uint8_t* q8 = q8_blocks +
        static_cast<size_t>(packed) * static_cast<size_t>(q8_stride_blocks) * kQ8KBytes;
    expert_rows<QT, 1, kThree>(
        reinterpret_cast<const uint8_t*>(base) + down_offset, &q8, &o, 1, n, n_blocks,
        row0, rows_per_wave, s_lut);
}

// Verify batch: block y runs one unique expert for every token that chose it.
template <int QT, bool kThree>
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
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * rows_per_wave;
    const int group = blockIdx.y;
    const int total = static_cast<int>(group_counts[group]);
    const uint32_t off0 = group_offsets[group];
    const uint64_t base = table[group_expert_ids[group]];
    const size_t q8_stride = static_cast<size_t>(n_blocks) * kQ8KBytes;
    const uint8_t* matrix = nullptr;
    if (base != 0) {
        matrix = reinterpret_cast<const uint8_t*>(base) + down_offset;
        fill_lut(QT, s_lut);
        expert_barrier();
    }
    if (row0 >= n) return;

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
            expert_rows<QT, 1, kThree>(matrix, q8, o, 1, n, n_blocks, row0, rows_per_wave, s_lut);
        } else if (count == 2 && !kThree) {
            expert_rows<QT, 2, kThree>(matrix, q8, o, 2, n, n_blocks, row0, rows_per_wave, s_lut);
        } else if (count <= 4 && !kThree) {
            expert_rows<QT, 4, false>(matrix, q8, o, count, n, n_blocks, row0, rows_per_wave, s_lut);
        } else {
            expert_rows<QT, 8, kThree>(matrix, q8, o, count, n, n_blocks, row0, rows_per_wave, s_lut);
        }
    }
}

// expert_rows3_to takes four rows at a time.
int pick_rows_per_wave(int64_t rows, int n_blocks) {
    int r = n_blocks == 3 ? 4 : 1;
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
    const int rpw = pick_rows_per_wave(static_cast<int64_t>(rows) * __builtin_popcountll(choice_mask), n_blocks);
    const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw), __builtin_popcountll(choice_mask));
    const dim3 block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (weight_type) {
#define X(QT) case QT: \
        if (n_blocks == 3) hipLaunchKernelGGL((nano_expert_kernel<QT, true>), grid, block, 0, s, q8_blocks, table, ids, out, rows, n_blocks, down_offset, q8_stride_blocks, choice_mask, rpw); \
        else hipLaunchKernelGGL((nano_expert_kernel<QT, false>), grid, block, 0, s, q8_blocks, table, ids, out, rows, n_blocks, down_offset, q8_stride_blocks, choice_mask, rpw); \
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
    const int rpw = pick_rows_per_wave(static_cast<int64_t>(rows) * n_groups, n_blocks);
    const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw), n_groups);
    const dim3 block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (weight_type) {
#define X(QT) case QT: \
        if (n_blocks == 3) hipLaunchKernelGGL((nano_expert_grouped_kernel<QT, true>), grid, block, 0, s, q8_blocks, table, group_expert_ids, group_offsets, group_counts, item_q8_row, item_out_slot, out, rows, n_blocks, down_offset, rpw); \
        else hipLaunchKernelGGL((nano_expert_grouped_kernel<QT, false>), grid, block, 0, s, q8_blocks, table, group_expert_ids, group_offsets, group_counts, item_q8_row, item_out_slot, out, rows, n_blocks, down_offset, rpw); \
        break;
        SWIK_EXPERT_TYPES(X)
#undef X
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
