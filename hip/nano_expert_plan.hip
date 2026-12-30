// Sorts the router's picks by expert and fetches missed experts, so that a
// layer needs nothing from the host.
//
// The host keeps one table per layer with the address of every expert.  An
// address in host memory has bit 0 set; the copy kernel reads such experts over
// PCIe into scratch slots.  With no scratch slot left the expert kernels read
// the matrix from host memory directly.

#include "kernels.h"
#include "nano_expert_plan.h"
#include "nano_expert.h"

#include "launch.h"

namespace {

using sb32::expert_barrier;

struct PlanArgs {
    const uint32_t* ids;    // [tokens][used]
    const float*    probs;
    const uint64_t* table;  // address of each expert of the layer
    float*          weights;
    ExpertPlan*     plan;
    uint64_t        scratch;
    uint64_t        scratch_stride;
    uint32_t        down_offset;       // in VRAM slots
    uint32_t        host_down_offset;
    int32_t         tokens;
    int32_t         used;
    int32_t         scratch_slots;
    int32_t         norm;
    float           scale;
};

// Thread i handles pick i.
__global__ void __launch_bounds__(kPlanItems) nano_expert_plan_kernel(const PlanArgs a) {
    __shared__ uint32_t s_id[kPlanItems];
    __shared__ uint64_t s_addr[kPlanItems];
    __shared__ uint32_t s_count[kPlanItems]; // picks of the expert, at its first pick
    const int i = threadIdx.x, n = a.tokens * a.used;
    if (i < n) s_id[i] = a.ids[i];
    expert_barrier();

    int leader = i, before = 0;
    if (i < n) {
        uint32_t count = 0;
        for (int j = 0; j < n; ++j) {
            if (s_id[j] != s_id[i]) continue;
            if (j < leader) leader = j;
            if (j < i) ++before;
            ++count;
        }
        s_count[i] = leader == i ? count : 0;
        s_addr[i] = leader == i ? a.table[s_id[i]] : 0;
    }
    expert_barrier();

    if (i < n) {
        int group = 0, start = 0, copy = 0;
        for (int j = 0; j < leader; ++j) {
            if (s_count[j] == 0) continue;
            ++group;
            start += s_count[j];
            copy += static_cast<int>(s_addr[j] & 1);
        }
        a.plan->row[start + before] = static_cast<uint16_t>(i / a.used);
        a.plan->slot[start + before] = static_cast<uint16_t>(i);
        if (leader == i) {
            uint64_t addr = s_addr[i];
            uint32_t down = a.down_offset;
            if (addr & 1) {
                addr &= ~static_cast<uint64_t>(1);
                if (copy < a.scratch_slots) {
                    const uint64_t dst = a.scratch + a.scratch_stride * copy;
                    a.plan->copy_src[copy] = addr;
                    a.plan->copy_dst[copy] = dst;
                    addr = dst;
                } else {
                    down = a.host_down_offset;
                }
            }
            a.plan->up[group] = addr;
            a.plan->down[group] = addr + down;
            a.plan->first[group] = static_cast<uint16_t>(start);
        }
        // The host sums in choice order too, so the weights have its bits.
        const float p = a.probs[i];
        if (a.norm) {
            const float* row = a.probs + (i / a.used) * a.used;
            float sum = 0.0f;
            for (int c = 0; c < a.used; ++c) sum += row[c];
            sum = sum > 6.103515625e-5f ? sum : 6.103515625e-5f;
            a.weights[i] = (p / sum) * a.scale;
        } else {
            a.weights[i] = p * a.scale;
        }
    }
    if (i == 0) {
        int groups = 0, copies = 0;
        for (int j = 0; j < n; ++j) {
            if (s_count[j] == 0) continue;
            ++groups;
            copies += static_cast<int>(s_addr[j] & 1);
        }
        a.plan->first[groups] = static_cast<uint16_t>(n);
        a.plan->n_groups = groups;
        a.plan->n_copies = copies < a.scratch_slots ? copies : a.scratch_slots;
    }
}

constexpr int kFetchGroups = 128;
constexpr int kFetchBlock = 256;
constexpr int kFetchSteps = 4;
constexpr int kFetchUnits = kFetchBlock * kFetchSteps; // 16 KB per piece

struct FetchArgs {
    const ExpertPlan* plan;
    uint32_t up_units;    // 16-byte units
    uint32_t down_units;
    uint32_t down_offset; // in VRAM slots
    uint32_t host_down_offset;
};

__global__ void __launch_bounds__(kFetchBlock) nano_expert_fetch_kernel(const FetchArgs a) {
    const uint32_t units = a.up_units + a.down_units;
    const int pieces = (units + kFetchUnits - 1) / kFetchUnits;
    const int total = a.plan->n_copies * pieces;
    for (int piece = blockIdx.x; piece < total; piece += kFetchGroups) {
        const int job = piece / pieces;
        const uint64_t src = a.plan->copy_src[job], dst = a.plan->copy_dst[job];
        const uint32_t unit0 = static_cast<uint32_t>(piece % pieces) * kFetchUnits + threadIdx.x;
#pragma unroll
        for (int k = 0; k < kFetchSteps; ++k) {
            const uint32_t unit = unit0 + k * kFetchBlock;
            if (unit >= units) break;
            const bool up = unit < a.up_units;
            const uint64_t at = static_cast<uint64_t>(up ? unit : unit - a.up_units) * 16;
            const uint4 v = *reinterpret_cast<const uint4*>(src + (up ? 0 : a.host_down_offset) + at);
            *reinterpret_cast<uint4*>(dst + (up ? 0 : a.down_offset) + at) = v;
        }
    }
}

} // namespace

extern "C" {

int32_t my_hip_nano_expert_plan(
    const uint32_t* ids, const float* probs, const uint64_t* table, float* weights, void* plan,
    uint64_t scratch, uint64_t scratch_stride, int32_t scratch_slots, uint32_t down_offset,
    uint32_t host_down_offset, int32_t tokens, int32_t used, int32_t norm, float scale, void* stream
) {
    if (ids == nullptr || probs == nullptr || table == nullptr || weights == nullptr ||
        plan == nullptr || tokens <= 0 || used <= 0 || tokens * used > kPlanItems ||
        scratch_slots < 0 || scratch_slots > kPlanCopies || (scratch_slots > 0 && scratch == 0)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const PlanArgs a = {ids, probs, table, weights, static_cast<ExpertPlan*>(plan), scratch,
                        scratch_stride, down_offset, host_down_offset, tokens, used, scratch_slots,
                        norm, scale};
    hipLaunchKernelGGL(nano_expert_plan_kernel, dim3(1), dim3(kPlanItems), 0,
                       static_cast<hipStream_t>(stream), a);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_expert_fetch(
    const void* plan, uint32_t up_bytes, uint32_t down_bytes, uint32_t down_offset,
    uint32_t host_down_offset, void* stream
) {
    if (plan == nullptr || up_bytes == 0 || down_bytes == 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    // Both layouts pad the matrices to 16 bytes.
    const FetchArgs a = {static_cast<const ExpertPlan*>(plan), (up_bytes + 15) / 16,
                         (down_bytes + 15) / 16, down_offset, host_down_offset};
    hipLaunchKernelGGL(nano_expert_fetch_kernel, dim3(kFetchGroups), dim3(kFetchBlock), 0,
                       static_cast<hipStream_t>(stream), a);
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
