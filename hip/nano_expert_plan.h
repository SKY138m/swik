// The routed experts of one layer as the GPU sorts them itself, shared by the
// kernels that write the plan, fetch missed experts and compute them.
#pragma once

#include <stdint.h>

namespace {

constexpr int kPlanItems = 320;  // 32 tokens with 10 experts
constexpr int kPlanCopies = 64;

struct ExpertPlan {
    int32_t  n_groups;
    int32_t  n_copies;
    uint64_t up[kPlanItems];         // matrices of an expert, in VRAM or host memory
    uint64_t down[kPlanItems];
    uint64_t copy_src[kPlanCopies];  // missed experts to copy into scratch slots
    uint64_t copy_dst[kPlanCopies];
    uint16_t first[kPlanItems + 1];  // items of group g: first[g] .. first[g + 1]
    uint16_t row[kPlanItems];        // token of an item
    uint16_t slot[kPlanItems];       // output slot of an item
};
static_assert(sizeof(ExpertPlan) <= 8192, "gpu::ExpertPlan reserves 8 KB");

} // namespace
