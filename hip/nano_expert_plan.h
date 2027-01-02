// The routed experts of one layer as the GPU sorts them itself, shared by the
// kernels that write the plan, fetch missed experts and compute them.
#pragma once

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kPlanItems = 320;  // 32 tokens with 10 experts
constexpr int kPlanCopies = 64;

struct ExpertPlan {
    int32_t  n_groups;
    int32_t  n_copies;
    uint64_t up[kPlanItems];         // matrices of an expert, in VRAM or host memory;
                                     // bit 0 marks a missed expert's scratch slot
    uint64_t down[kPlanItems];
    uint64_t copy_src[kPlanCopies];  // missed experts to copy into scratch slots
    uint64_t copy_dst[kPlanCopies];
    uint16_t first[kPlanItems + 1];  // items of group g: first[g] .. first[g + 1]
    uint16_t row[kPlanItems];        // token of an item
    uint16_t slot[kPlanItems];       // output slot of an item
};
static_assert(sizeof(ExpertPlan) <= 8192, "gpu::ExpertPlan reserves 8 KB");

// How the copies of a pass and its layers find each other (VRAM).  Word [l]
// belongs to layer l; every pass raises it.
constexpr int kFetchGroups = 16;
constexpr int kBoardLayers = 64;
constexpr int kPredMax = 16;           // predicted experts of one layer
struct FetchBoard {
    uint32_t picked[kBoardLayers];     // number of the pass, once the picks are out
    uint32_t copied[2][kBoardLayers];  // plus kFetchGroups once the up / down matrices are there
    uint32_t lost;                     // kFetchGroups * pass, once a wait of that pass gave up
    uint32_t stats_on;                 // nonzero: the kernels record their waits
    // Prefetch: the experts the layer before expects this layer to pick.
    uint32_t predicted[kBoardLayers];  // number of the pass, once pred_ids is out
    uint32_t spec_gate[kBoardLayers];  // plus one per copy block that stopped prefetching
    uint32_t pred_ids[kBoardLayers][kPredMax];  // most likely first
    uint64_t spec_min[kBoardLayers];   // pass << 8 | (255 - experts every block prefetched)
    // Statistics since the board was last cleared.
    uint64_t real_layers;              // layers with missed experts
    uint64_t real_misses;              // missed experts
    uint64_t served;                   // of those, copied from the prefetch slots
    uint64_t listed;                   // predicted experts outside VRAM
    uint64_t ready;                    // of those, prefetched completely
    uint64_t pick_ticks[kBoardLayers]; // from the picks to the last copy, 100 MHz
    uint64_t pick_count[kBoardLayers];
    uint64_t wait_ticks[2][kBoardLayers]; // expert workgroups that waited for a copy
    uint64_t wait_count[2][kBoardLayers];
};
// gpu::PassFetch reads and writes these by offset.
static_assert(offsetof(FetchBoard, lost) == 768 && offsetof(FetchBoard, predicted) == 776 &&
              offsetof(FetchBoard, pred_ids) == 1288 && offsetof(FetchBoard, spec_min) == 5384 &&
              offsetof(FetchBoard, real_layers) == 5896 && sizeof(FetchBoard) == 9008,
              "FetchBoard layout");
static_assert(sizeof(FetchBoard) <= 16384, "gpu::PassFetch reserves 16 KB");

// Polls before a wait gives up.  Rarely Windows holds one of the two launches
// back until the other has ended; the layers then read the missed experts from
// host memory.  The copies give up first, after some milliseconds.
#if defined(EMU)
constexpr uint32_t kFetchPolls = 1u << 30;
constexpr uint32_t kLayerPolls = 1u << 30;
#else
constexpr uint32_t kFetchPolls = 20000;
constexpr uint32_t kLayerPolls = 40000;
#endif

// Wait until `word` has reached `want`; false once `lost` holds `mark`, which a
// wait that gives up writes there.  Follow with board_acquire() in every thread
// that reads what was announced.
__device__ inline bool board_wait(const uint32_t* word, uint32_t want, uint32_t* lost,
                                  uint32_t mark, uint32_t polls) {
    for (uint32_t i = 0; i < polls; ++i) {
        const uint32_t v = __hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (static_cast<int32_t>(v - want) >= 0) return true;
        if (__hip_atomic_load(lost, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == mark) return false;
        __builtin_amdgcn_s_sleep(1);
    }
    __hip_atomic_store(lost, mark, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return false;
}

// Speculative verify rows (token >= 1) whose picked expert is outside VRAM.
// A missed expert is fetched only if token 0 picks it or some pick of it has a
// combine weight of at least `min_weight` (probability over its row's sum).
// Otherwise its picks are dropped (`mode` 1: kept weights unchanged, 2: kept
// weights renormalized) or replaced by the best available expert by router
// score (3).  The plan and the fetch kernel apply the same rule.
constexpr uint32_t kDropped = 0xFFFFFFFFu;
constexpr float kWeightFloor = 6.103515625e-5f;

__device__ inline float spec_row_sum(const float* probs, int row, int used) {
    float sum = 0.0f;
    for (int c = 0; c < used; ++c) sum += probs[row * used + c];
    return sum > kWeightFloor ? sum : kWeightFloor;
}

__device__ inline bool spec_big(float p, float row_sum, int pick, int used, float min_weight) {
    return pick < used || p / row_sum >= min_weight;
}

__device__ inline void board_acquire() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }
__device__ inline void board_release() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); }

__device__ inline void board_add(uint64_t* word, uint64_t n) {
    __hip_atomic_fetch_add(word, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// A workgroup waited `ticks` for the copy counter `copied`; `lost` is the
// board's word of that name.
__device__ inline void board_note_wait(uint32_t* lost, const uint32_t* copied, uint64_t ticks) {
    FetchBoard* b = reinterpret_cast<FetchBoard*>(lost - offsetof(FetchBoard, lost) / 4);
    const int at = static_cast<int>(copied - &b->copied[0][0]);
    board_add(&b->wait_ticks[at / kBoardLayers][at % kBoardLayers], ticks);
    board_add(&b->wait_count[at / kBoardLayers][at % kBoardLayers], 1);
}

} // namespace
