// Routed experts with their addresses and token lists in the launch itself.
//
// nano_expert_grouped_kernel reads a pointer table and five index arrays that
// the host copies to VRAM before every launch.  Here they travel with the
// kernel arguments, so nothing has to be copied first, and the up projection
// goes on to relu(16 tanh(x / 16))^2 and Q8_K: a workgroup owns the 256 rows of
// one Q8_K block and keeps them in LDS.
//
// Same bits as nano_expert_grouped_kernel followed by nano_act_kernel<true>.

#include "kernels.h"
#include "nano_act.h"
#include "nano_expert_plan.h"

#include "nano_expert.h" // contraction is off from here on

#include "launch.h"

namespace {

using namespace nano_wave;
using namespace sb32;

constexpr int kMaxGroups = 160;
constexpr int kMaxItems = 160;
constexpr int kTokens = 8;     // activation rows per pass over the weights
constexpr int kBlockRows = 256;

struct ExpertBatch {
    const uint8_t* q8;   // activation rows of n_blocks Q8_K blocks
    void*          out;  // up: Q8_K blocks, down: f32 rows; one row set per slot
    int32_t        n;
    int32_t        n_blocks;
    int32_t        down_offset;
    int32_t        rows_per_wave;
    uint64_t       base[kMaxGroups];      // expert address
    uint16_t       first[kMaxGroups + 1]; // items of group g: first[g] .. first[g + 1]
    uint16_t       row[kMaxItems];        // activation row of an item
    uint16_t       slot[kMaxItems];       // output slot of an item
};
static_assert(sizeof(ExpertBatch) <= 4096, "kernel arguments are limited to 4 KB");

// Rows [row0, row0 + rows) of items [at, at + count) with the widest decode
// that still fits the registers.
template <int QT, class Store>
__device__ __forceinline__ void rows_of(
    const Store& store, const uint8_t* matrix, const uint8_t* const* q8, int count,
    int n, int n_blocks, int row0, int rows, const uint64_t* lut
) {
    if (count == 1) {
        expert_rows_to<QT, 1, 1>(store, matrix, q8, 1, n, n_blocks, row0, rows, lut);
    } else if (count == 2) {
        expert_rows_to<QT, 2, 2>(store, matrix, q8, 2, n, n_blocks, row0, rows, lut);
    } else if (count <= 4) {
        expert_rows_to<QT, 4, 1>(store, matrix, q8, count, n, n_blocks, row0, rows, lut);
    } else {
        expert_rows_to<QT, 8, 1>(store, matrix, q8, count, n, n_blocks, row0, rows, lut);
    }
}

// The same for the up matrices.
template <int QT, class Store>
__device__ __forceinline__ void up_rows_of(
    const Store& store, const uint8_t* matrix, const uint8_t* const* q8, int count,
    int n, int row0, int rows, const uint64_t* lut
) {
    if (count == 1) expert_rows3_to<QT, 1, 2>(store, matrix, q8, 1, n, row0, rows, lut);
    else expert_rows3_to<QT, 8, 1>(store, matrix, q8, count, n, row0, rows, lut);
}

// Block `block_x` of the activations of items first .. end.  `Args` has the
// buffers and shapes, `Items` the rows and slots.
template <int QT, class Args, class Items>
__device__ __forceinline__ void up_act_block(
    const Args& a, const Items& items, const uint8_t* matrix, int first, int end, int block_x,
    const uint64_t* lut, float4 (*val)[kBlockRows / 4]
) {
    const int wave = threadIdx.x >> 5;
    const size_t stride = static_cast<size_t>(a.n_blocks) * kQ8KBytes;
    const int block0 = block_x * kBlockRows;
    constexpr int kRows = kBlockRows / 8;

    for (int at = first; at < end; at += kTokens) {
        const int count = end - at < kTokens ? end - at : kTokens;
        const uint8_t* q8[kTokens];
#pragma unroll
        for (int c = 0; c < kTokens; ++c) {
            q8[c] = a.q8 + static_cast<size_t>(items.row[c < count ? at + c : at]) * stride;
        }
        const auto store = [&](int t, int row, float v) {
            reinterpret_cast<float*>(val[t])[row - block0] = v;
        };
        up_rows_of<QT>(store, matrix, q8, count, a.n, block0 + wave * kRows, kRows, lut);
        expert_barrier();
        // Wave c quantizes the block of token c.
        if (wave < count) {
            const size_t block = static_cast<size_t>(items.slot[at + wave]) * (a.n / kBlockRows) + block_x;
            store_q8k<true>(reinterpret_cast<const float*>(val[wave]),
                            static_cast<uint8_t*>(a.out) + block * kQ8KBytes);
        }
        expert_barrier();
    }
}

template <int QT, class Args, class Items>
__device__ __forceinline__ void down_rows(
    const Args& a, const Items& items, const uint8_t* matrix, int first, int end, int row0,
    const uint64_t* lut
) {
    const size_t stride = static_cast<size_t>(a.n_blocks) * kQ8KBytes;
    for (int at = first; at < end; at += kTokens) {
        const int count = end - at < kTokens ? end - at : kTokens;
        const uint8_t* q8[kTokens];
        float* o[kTokens];
#pragma unroll
        for (int c = 0; c < kTokens; ++c) {
            const int i = c < count ? at + c : at;
            q8[c] = a.q8 + static_cast<size_t>(items.row[i]) * stride;
            o[c] = static_cast<float*>(a.out) + static_cast<size_t>(items.slot[i]) * a.n;
        }
        const auto store = [&](int t, int row, float v) { o[t][row] = v; };
        rows_of<QT>(store, matrix, q8, count, a.n, a.n_blocks, row0, a.rows_per_wave, lut);
    }
}

// Block x of the activations of every item of group y.
template <int QT>
__global__ void __launch_bounds__(256) nano_expert_up_act_kernel(const ExpertBatch a) {
    __shared__ uint64_t s_lut[lut_bytes(QT) / 8];
    __shared__ float4 s_val[kTokens][kBlockRows / 4];
    fill_lut(QT, s_lut);
    expert_barrier();
    const int group = blockIdx.y;
    up_act_block<QT>(a, a, reinterpret_cast<const uint8_t*>(a.base[group]) + a.down_offset,
                     a.first[group], a.first[group + 1], blockIdx.x, s_lut, s_val);
}

template <int QT>
__global__ void __launch_bounds__(256) nano_expert_down_kernel(const ExpertBatch a) {
    __shared__ uint64_t s_lut[lut_bytes(QT) / 8];
    fill_lut(QT, s_lut);
    expert_barrier();

    const int row0 = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * a.rows_per_wave;
    if (row0 >= a.n) return;
    const int group = blockIdx.y;
    down_rows<QT>(a, a, reinterpret_cast<const uint8_t*>(a.base[group]) + a.down_offset,
                  a.first[group], a.first[group + 1], row0, s_lut);
}

// The same experts from a plan the GPU made.  The grid covers the most groups
// the picks can have; the workgroups of absent groups end at once.
struct PlannedBatch {
    const uint8_t*    q8;
    void*             out;
    const ExpertPlan* plan;
    int32_t           n;
    int32_t           n_blocks;
    int32_t           rows_per_wave;
    // Set while a launch on another stream copies the missed experts: their
    // matrices are there once `copied` has reached `want`.
    const uint32_t*   copied;
    uint32_t*         lost;  // gets `want` when they do not come
    uint32_t*         late;  // host-visible, gets 1 then
    uint32_t          want;
    uint32_t          host_offset; // of the matrix, in the expert in host memory
};

// Address of a matrix of the plan, for all threads after the next barrier and
// matrix_there().  The first thread waits for a missed one, or takes the
// original in host memory if the copies are lost.
__device__ __forceinline__ void find_matrix(
    const PlannedBatch& a, uint64_t home, uint64_t* s_at, uint32_t* s_waited
) {
    if (threadIdx.x != 0) return;
    uint64_t at = home & ~static_cast<uint64_t>(1);
    uint32_t waited = 0;
    if ((home & 1) && a.copied != nullptr) {
        waited = 1;
        const bool timed = __hip_atomic_load(a.lost + 1, __ATOMIC_RELAXED, // stats_on
                                             __HIP_MEMORY_SCOPE_AGENT) != 0;
        const uint64_t t0 = timed ? wall_clock64() : 0;
        const bool there = board_wait(a.copied, a.want, a.lost, a.want, kLayerPolls);
        if (there && timed) board_note_wait(a.lost, a.copied, wall_clock64() - t0);
        if (!there) {
            __hip_atomic_store(a.late, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            int copy = a.plan->n_copies - 1; // the slots ascend
            while (copy > 0 && a.plan->copy_dst[copy] > at) --copy;
            at = a.plan->copy_src[copy] + a.host_offset;
        }
    }
    *s_at = at;
    *s_waited = waited;
}
__device__ __forceinline__ const uint8_t* matrix_there(
    const PlannedBatch& a, const uint64_t* s_at, uint32_t waited
) {
    // Only a group that waited for a copied matrix needs the agent fence;
    // resident groups otherwise pay it on every block.
    if (waited) board_acquire();
    return reinterpret_cast<const uint8_t*>(*s_at);
}

// Up projections: item i of the plan reads latent row row[i], writes slot i.
struct UpItems {
    const uint16_t* row;
    struct { __device__ int operator[](int i) const { return i; } } slot;
};
// Down projections: item i reads the activations of slot i.
struct DownItems {
    struct { __device__ int operator[](int i) const { return i; } } row;
    const uint16_t* slot;
};

template <int QT>
__global__ void __launch_bounds__(256) nano_expert_up_planned_kernel(const PlannedBatch a) {
    __shared__ uint64_t s_lut[lut_bytes(QT) / 8];
    __shared__ float4 s_val[kTokens][kBlockRows / 4];
    const int group = blockIdx.y;
    if (group >= a.plan->n_groups) return;
    __shared__ uint64_t s_at;
    __shared__ uint32_t s_waited;
    find_matrix(a, a.plan->up[group], &s_at, &s_waited);
    fill_lut(QT, s_lut);
    expert_barrier();
    const uint8_t* matrix = matrix_there(a, &s_at, s_waited);
    const UpItems items = {a.plan->row, {}};
    up_act_block<QT>(a, items, matrix,
                     a.plan->first[group], a.plan->first[group + 1], blockIdx.x, s_lut, s_val);
}

template <int QT>
__global__ void __launch_bounds__(256) nano_expert_down_planned_kernel(const PlannedBatch a) {
    __shared__ uint64_t s_lut[lut_bytes(QT) / 8];
    const int group = blockIdx.y;
    if (group >= a.plan->n_groups) return;
    __shared__ uint64_t s_at;
    __shared__ uint32_t s_waited;
    find_matrix(a, a.plan->down[group], &s_at, &s_waited);
    fill_lut(QT, s_lut);
    expert_barrier();
    const uint8_t* matrix = matrix_there(a, &s_at, s_waited);

    const int row0 = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * a.rows_per_wave;
    if (row0 >= a.n) return;
    const DownItems items = {{}, a.plan->slot};
    down_rows<QT>(a, items, matrix,
                  a.plan->first[group], a.plan->first[group + 1], row0, s_lut);
}

int pick_rows_per_wave(int64_t rows) {
    int r = 1;
    while (r < 8 && rows / (2 * r) >= 5120) r *= 2;
    return r;
}

} // namespace

#define SWIK_EXPERT_TYPES(X) \
    X(kIQ2_XXS) X(kIQ2_XS) X(kIQ2_S) X(kIQ3_XXS) X(kIQ3_S) X(kIQ1_M)

extern "C" {

int32_t my_hip_nano_expert_batch(
    const uint8_t*  q8_blocks,
    void*           out,
    const uint64_t* group_base,
    const uint32_t* group_counts,
    const uint32_t* item_row,
    const uint32_t* item_slot,
    int32_t         n_groups,
    int32_t         rows,
    int32_t         n_blocks,
    int32_t         weight_type,
    int32_t         block_bytes_arg,
    int32_t         down_offset,
    int32_t         up_act,
    void*           stream
) {
    if (q8_blocks == nullptr || out == nullptr || group_base == nullptr ||
        group_counts == nullptr || item_row == nullptr || item_slot == nullptr ||
        n_groups <= 0 || n_groups > kMaxGroups || rows <= 0 || n_blocks <= 0 ||
        down_offset < 0 || block_bytes(weight_type) != block_bytes_arg ||
        (up_act && (rows % kBlockRows != 0 || n_blocks != 3))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    ExpertBatch a = {};
    a.q8 = q8_blocks;
    a.out = out;
    a.n = rows;
    a.n_blocks = n_blocks;
    a.down_offset = down_offset;
    a.rows_per_wave = pick_rows_per_wave(static_cast<int64_t>(rows) * n_groups);
    uint32_t items = 0;
    for (int g = 0; g < n_groups; ++g) {
        if (group_base[g] == 0 || group_counts[g] == 0 || items + group_counts[g] > kMaxItems) {
            return static_cast<int32_t>(hipErrorInvalidValue);
        }
        a.base[g] = group_base[g];
        a.first[g] = static_cast<uint16_t>(items);
        items += group_counts[g];
    }
    a.first[n_groups] = static_cast<uint16_t>(items);
    for (uint32_t i = 0; i < items; ++i) {
        if (item_row[i] > 0xFFFFu || item_slot[i] > 0xFFFFu) {
            return static_cast<int32_t>(hipErrorInvalidValue);
        }
        a.row[i] = static_cast<uint16_t>(item_row[i]);
        a.slot[i] = static_cast<uint16_t>(item_slot[i]);
    }
    const int wg_rows = up_act ? kBlockRows : 8 * a.rows_per_wave;
    const dim3 grid((rows + wg_rows - 1) / wg_rows, n_groups);
    const dim3 block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (weight_type) {
#define X(QT) case QT: \
        if (up_act) hipLaunchKernelGGL((nano_expert_up_act_kernel<QT>), grid, block, 0, s, a); \
        else hipLaunchKernelGGL((nano_expert_down_kernel<QT>), grid, block, 0, s, a); \
        break;
        SWIK_EXPERT_TYPES(X)
#undef X
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_expert_planned(
    const uint8_t* q8_blocks,
    void*          out,
    const void*    plan,
    int32_t        max_groups,
    int32_t        rows,
    int32_t        n_blocks,
    int32_t        weight_type,
    int32_t        block_bytes_arg,
    int32_t        up_act,
    const uint32_t* copied,
    uint32_t*      lost,
    uint32_t*      late,
    uint32_t       want,
    uint32_t       host_offset,
    void*          stream
) {
    if (q8_blocks == nullptr || out == nullptr || plan == nullptr || max_groups <= 0 ||
        max_groups > kPlanItems || rows <= 0 || n_blocks <= 0 ||
        block_bytes(weight_type) != block_bytes_arg ||
        (up_act && (rows % kBlockRows != 0 || n_blocks != 3))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const PlannedBatch a = {q8_blocks, out, static_cast<const ExpertPlan*>(plan), rows, n_blocks,
                            pick_rows_per_wave(static_cast<int64_t>(rows) * max_groups),
                            copied, lost, late, want, host_offset};
    const int wg_rows = up_act ? kBlockRows : 8 * a.rows_per_wave;
    const dim3 grid((rows + wg_rows - 1) / wg_rows, max_groups);
    const dim3 block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (weight_type) {
#define X(QT) case QT: \
        if (up_act) hipLaunchKernelGGL((nano_expert_up_planned_kernel<QT>), grid, block, 0, s, a); \
        else hipLaunchKernelGGL((nano_expert_down_planned_kernel<QT>), grid, block, 0, s, a); \
        break;
        SWIK_EXPERT_TYPES(X)
#undef X
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
