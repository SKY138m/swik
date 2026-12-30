// The routed experts of one layer as the GPU sorts them itself, shared by the
// kernels that write the plan, fetch missed experts and compute them.
#pragma once

#include <hip/hip_runtime.h>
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
struct FetchBoard {
    uint32_t picked[kBoardLayers];     // number of the pass, once the picks are out
    uint32_t copied[2][kBoardLayers];  // plus kFetchGroups once the up / down matrices are there
    uint32_t lost;                     // kFetchGroups * pass, once a wait of that pass gave up
    uint32_t promo_lost;               // pass, once a promotion wait of that pass gave up
};
static_assert(sizeof(FetchBoard) <= 1024, "gpu::PassFetch reserves 1 KB");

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

__device__ inline void board_acquire() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }
__device__ inline void board_release() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); }

// Promotion copies of the previous token finish on the copy stream after the
// pass that queued them.  The next pass waits for a layer's promotion before
// it reads that layer's expert addresses.  `word[l]` reaches `want` after the
// layer's copies and table updates are done.
__device__ inline bool promo_wait(const uint32_t* word, uint32_t want, uint32_t* lost,
                                  uint32_t mark, uint32_t polls) {
    for (uint32_t i = 0; i < polls; ++i) {
        const uint32_t v = __hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (static_cast<int32_t>(v - want) >= 0) return true;
        if (lost != nullptr &&
            __hip_atomic_load(lost, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == mark) {
            return false;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    if (lost != nullptr) {
        __hip_atomic_store(lost, mark, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    return false;
}

#if defined(EMU)
constexpr uint32_t kPromoPolls = 1u << 30;
#else
constexpr uint32_t kPromoPolls = 1u << 26;
#endif

} // namespace
