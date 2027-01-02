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
            uint32_t down = a.down_offset, missed = 0;
            if (addr & 1) {
                addr &= ~static_cast<uint64_t>(1);
                if (copy < a.scratch_slots) {
                    const uint64_t dst = a.scratch + a.scratch_stride * copy;
                    a.plan->copy_src[copy] = addr;
                    a.plan->copy_dst[copy] = dst;
                    addr = dst;
                    missed = 1;
                } else {
                    down = a.host_down_offset;
                }
            }
            a.plan->up[group] = addr | missed;
            a.plan->down[group] = (addr + down) | missed;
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

// nano_expert_plan_kernel for a verify batch under a NanoSpecMiss rule.  Token
// 0 keeps all of its picks.  A pick of a later token whose expert is outside
// VRAM and not wanted by the rule is dropped or replaced.  Copy slots follow
// the first picks of the kept missed experts in pick order, as in
// nano_pass_fetch_kernel.
constexpr int kSpecExperts = 512;

struct SpecPlanArgs {
    PlanArgs     p;
    NanoSpecMiss s;
};

__global__ void __launch_bounds__(kPlanItems) nano_expert_plan_spec_kernel(const SpecPlanArgs sa) {
    const PlanArgs& a = sa.p;
    const NanoSpecMiss& r = sa.s;
    __shared__ uint32_t s_orig[kPlanItems];
    __shared__ uint32_t s_id[kPlanItems];     // effective id, kDropped for dropped picks
    __shared__ float    s_p[kPlanItems];      // effective probability
    __shared__ float    s_sum[kPlanItems / 2]; // original row sums
    __shared__ uint8_t  s_big[kPlanItems];
    __shared__ uint8_t  s_miss[kPlanItems];
    __shared__ uint8_t  s_keep[kPlanItems];   // the original pick is kept as it is
    __shared__ int16_t  s_rank[kPlanItems];   // copy rank at the first pick of a kept miss
    __shared__ uint8_t  s_ok[kSpecExperts];   // replacements: resident or fetched
    __shared__ uint64_t s_addr[kPlanItems];
    __shared__ uint32_t s_count[kPlanItems];
    __shared__ int32_t  s_copies;
    const int i = threadIdx.x, n = a.tokens * a.used;

    if (i < n) {
        s_orig[i] = a.ids[i];
        s_p[i] = a.probs[i];
    }
    if (i < a.tokens) s_sum[i] = spec_row_sum(a.probs, i, a.used);
    expert_barrier();
    if (i < n) {
        s_miss[i] = static_cast<uint8_t>(a.table[s_orig[i]] & 1);
        s_big[i] = spec_big(s_p[i], s_sum[i / a.used], i, a.used, r.min_weight);
    }
    expert_barrier();
    if (i < n) {
        bool keep = s_miss[i] == 0;
        for (int j = 0; j < n && !keep; ++j) keep = s_orig[j] == s_orig[i] && s_big[j] != 0;
        s_keep[i] = keep;
        s_id[i] = keep ? s_orig[i] : kDropped;
        if (!keep) s_p[i] = 0.0f;
    }
    if (r.mode == 3) {
        for (int e = i; e < r.n_expert; e += blockDim.x) s_ok[e] = (a.table[e] & 1) == 0;
    }
    expert_barrier();
    if (r.mode == 3 && i < n && s_miss[i] && s_keep[i]) s_ok[s_orig[i]] = 1;
    expert_barrier();
    if (r.mode == 3 && i >= 1 && i < a.tokens) {
        // Token i replaces its dropped picks one by one with the best-scoring
        // available expert it does not use yet (ties: lower id).
        const float* sel = r.sel + static_cast<size_t>(i) * r.n_expert;
        const float* prob = r.prob_all + static_cast<size_t>(i) * r.n_expert;
        for (int c = 0; c < a.used; ++c) {
            const int at = i * a.used + c;
            if (s_id[at] != kDropped) continue;
            int best = -1;
            float best_score = -INFINITY;
            for (int e = 0; e < r.n_expert; ++e) {
                if (!s_ok[e]) continue;
                bool used_already = false;
                for (int k = 0; k < a.used && !used_already; ++k)
                    used_already = s_id[i * a.used + k] == static_cast<uint32_t>(e);
                if (used_already) continue;
                float score = sel[e];
                if (score != score) score = -INFINITY;
                if (best < 0 || score > best_score) {
                    best = e;
                    best_score = score;
                }
            }
            if (best >= 0) {
                s_id[at] = static_cast<uint32_t>(best);
                s_p[at] = prob[best];
            }
        }
    }
    if (i == 0) {
        int rank = 0;
        for (int j = 0; j < n; ++j) {
            s_rank[j] = -1;
            if (!s_miss[j] || !s_keep[j]) continue;
            int first = 0;
            while (s_orig[first] != s_orig[j]) ++first;
            if (first == j) s_rank[j] = static_cast<int16_t>(rank++);
        }
        s_copies = rank < a.scratch_slots ? rank : a.scratch_slots;
    }
    expert_barrier();

    const bool live = i < n && s_id[i] != kDropped;
    int leader = i, before = 0;
    if (live) {
        uint32_t count = 0;
        for (int j = 0; j < n; ++j) {
            if (s_id[j] != s_id[i]) continue;
            if (j < leader) leader = j;
            if (j < i) ++before;
            ++count;
        }
        s_count[i] = leader == i ? count : 0;
        s_addr[i] = leader == i ? a.table[s_id[i]] : 0;
    } else if (i < n) {
        s_count[i] = 0;
        s_addr[i] = 0;
    }
    expert_barrier();

    if (live) {
        int group = 0, start = 0;
        for (int j = 0; j < leader; ++j) {
            if (s_count[j] == 0) continue;
            ++group;
            start += s_count[j];
        }
        a.plan->row[start + before] = static_cast<uint16_t>(i / a.used);
        a.plan->slot[start + before] = static_cast<uint16_t>(i);
        if (leader == i) {
            uint64_t addr = s_addr[i];
            uint32_t down = a.down_offset, missed = 0;
            if (addr & 1) {
                addr &= ~static_cast<uint64_t>(1);
                int first = 0;
                while (s_orig[first] != s_id[i]) ++first;
                const int copy = s_rank[first];
                if (copy >= 0 && copy < a.scratch_slots) {
                    const uint64_t dst = a.scratch + a.scratch_stride * copy;
                    a.plan->copy_src[copy] = addr;
                    a.plan->copy_dst[copy] = dst;
                    addr = dst;
                    missed = 1;
                } else {
                    down = a.host_down_offset;
                }
            }
            a.plan->up[group] = addr | missed;
            a.plan->down[group] = (addr + down) | missed;
            a.plan->first[group] = static_cast<uint16_t>(start);
        }
    }
    if (i < n) {
        // Mode 1 keeps the weights of the full row; 2 and 3 renormalize over
        // the picks that remain.
        const int row = i / a.used;
        float w = 0.0f;
        if (s_id[i] != kDropped) {
            float sum = s_sum[row];
            if (r.mode != 1) {
                sum = 0.0f;
                for (int c = 0; c < a.used; ++c) sum += s_p[row * a.used + c];
                sum = sum > kWeightFloor ? sum : kWeightFloor;
            }
            w = a.norm ? (s_p[i] / sum) * a.scale : s_p[i] * a.scale;
        } else {
            float* out = r.down_out + static_cast<size_t>(i) * r.d;
            for (int k = 0; k < r.d; ++k) out[k] = 0.0f;
        }
        a.weights[i] = w;
    }
    if (i == 0) {
        int groups = 0, kept = 0;
        for (int j = 0; j < n; ++j) {
            if (s_count[j] == 0) continue;
            ++groups;
            kept += s_count[j];
        }
        a.plan->first[groups] = static_cast<uint16_t>(kept);
        a.plan->n_groups = groups;
        a.plan->n_copies = s_copies;
    }
}

// 64 KB on their way at a time keep PCIe 5 x16 busy.  With more, kernels beside
// the copy wait behind its queue: a VRAM read of 7.5 us took 40 us and longer
// beside 128 groups with four loads each.  kFetchGroups is 16.
constexpr int kFetchBlock = 256; // units of 16 bytes: 4 KB per piece

// One matrix of every missed expert.
struct FetchArgs {
    const ExpertPlan* plan;
    uint32_t units;       // 16-byte units
    uint32_t offset;      // in VRAM slots
    uint32_t host_offset;
};

__global__ void __launch_bounds__(kFetchBlock) nano_expert_fetch_kernel(const FetchArgs a) {
    const int pieces = (a.units + kFetchBlock - 1) / kFetchBlock;
    const int total = a.plan->n_copies * pieces;
    for (int piece = blockIdx.x; piece < total; piece += kFetchGroups) {
        const int job = piece / pieces;
        const uint64_t src = a.plan->copy_src[job] + a.host_offset;
        const uint64_t dst = a.plan->copy_dst[job] + a.offset;
        const uint32_t unit = static_cast<uint32_t>(piece % pieces) * kFetchBlock + threadIdx.x;
        if (unit >= a.units) continue;
        const uint64_t at = static_cast<uint64_t>(unit) * 16;
        // The store waits for the load, and the next load comes after it.
        const uint4 v = *reinterpret_cast<const uint4*>(src + at);
        *reinterpret_cast<uint4*>(dst + at) = v;
    }
}

// The missed experts of all layers of a pass, copied by one launch on a stream
// of its own.  A layer's copies start when the router has its picks, and only
// the expert kernels wait for them.
struct PassLayer {
    const uint64_t* table;    // null: no routed experts
    uint64_t        scratch;  // region of this layer's missed experts
    uint32_t units[2];        // of the up and the down matrix, 16 bytes each
    uint32_t offset[2];       // in VRAM slots
    uint32_t host_offset[2];
    int32_t         scratch_slots;
};
struct PassFetchArgs {
    FetchBoard*     board;
    uint32_t*       late;     // host-visible, gets 1 when a wait gives up
    const uint32_t* ids;      // of the layer that runs, [items]
    uint64_t        scratch_stride;
    const float*    probs;    // [items], read with spec_mode != 0
    uint32_t        pass;
    int32_t         items;
    int32_t         used;
    int32_t         spec_mode;
    float           min_weight;
    // Prefetch into `pre_slots` VRAM slots: bit l of pre_layers says that
    // layer l has a prediction of pre_k experts.  pre_k 0: off.
    uint64_t        pre_region;
    uint64_t        pre_layers;
    int32_t         pre_slots;
    int32_t         pre_k;
    uint32_t        stats_on;
    PassLayer       layer[kBoardLayers];
};
static_assert(sizeof(PassFetchArgs) <= 4096, "kernel arguments are limited to 4 KB");

// With prefetch the kernel copies, while a layer still computes, the experts
// that the layer before predicted for the next one into slots of their own.
// It stops as soon as that layer's router has its picks, except for the expert
// it is copying when that one was picked; so a wrong prediction delays a needed
// copy by no more than a few pieces.  A picked expert that every block has
// prefetched then moves from its VRAM slot instead of over PCIe.
__global__ void __launch_bounds__(kFetchBlock) nano_pass_fetch_kernel(const PassFetchArgs a) {
    __shared__ uint32_t s_id[kFetchBlock];
    __shared__ uint64_t s_miss[kFetchBlock]; // host address of a missed expert, at its first pick
    __shared__ uint64_t s_src[kPlanCopies];
    __shared__ uint8_t s_near[kPlanCopies];  // the source is a prefetch slot
    __shared__ uint32_t s_pre_id[kPredMax];
    __shared__ uint64_t s_pre_src[kPredMax];
    __shared__ int32_t s_pre;                // experts to prefetch
    __shared__ int32_t s_stop;               // 1: finish this expert and stop, 2: stop now
    __shared__ int32_t s_copies;             // -1: the pass has stopped
    __shared__ uint32_t s_big[kFetchBlock];  // spec: this pick may cause a copy
    const int i = threadIdx.x;
    const bool spec = a.spec_mode != 0 && a.items > a.used;
    const bool leader_block = blockIdx.x == 0;
    const uint32_t all = a.pass * kFetchGroups;
    if (i == 0 && leader_block) {
        __hip_atomic_store(&a.board->stats_on, a.stats_on, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
    }
    int prev = -1;
    for (int l = 0; l < kBoardLayers; ++l) {
        const PassLayer& layer = a.layer[l];
        if (layer.table == nullptr) continue;
        const bool predicted = a.pre_k > 0 && (a.pre_layers >> l & 1) != 0;
        if (predicted) {
            if (i == 0) {
                // The prefetch slots are free once every block has copied from
                // them for the layer before.
                const bool there =
                    (prev < 0 || board_wait(&a.board->copied[1][prev], all, &a.board->lost, all,
                                            kFetchPolls)) &&
                    board_wait(&a.board->predicted[l], a.pass, &a.board->lost, all, kFetchPolls);
                if (!there) __hip_atomic_store(a.late, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                s_copies = there ? 0 : -1;
                s_stop = 0;
            }
            expert_barrier();
            if (s_copies < 0) return;
            board_acquire();
            if (i < a.pre_k) {
                s_pre_id[i] = a.board->pred_ids[l][i];
                const uint64_t home = layer.table[s_pre_id[i]];
                s_pre_src[i] = home & 1 ? home : 0;
            }
            expert_barrier();
            if (i == 0) {
                int n = 0;
                for (int j = 0; j < a.pre_k; ++j) {
                    if (s_pre_src[j] == 0 || n >= a.pre_slots) continue;
                    s_pre_id[n] = s_pre_id[j];
                    s_pre_src[n] = s_pre_src[j] & ~static_cast<uint64_t>(1);
                    ++n;
                }
                s_pre = n;
            }
            expert_barrier();

            const int n_pre = s_pre;
            int done = 0;
            for (int job = 0; job < n_pre; ++job) {
                bool stopped = false;
                for (int part = 0; part < 2 && !stopped; ++part) {
                    const uint32_t units = layer.units[part];
                    const int pieces = (units + kFetchBlock - 1) / kFetchBlock;
                    const int rounds = (pieces + kFetchGroups - 1) / kFetchGroups;
                    for (int r = 0; r < rounds; ++r) {
                        if ((r & 3) == 0) {
                            expert_barrier();
                            if (i == 0 && s_stop != 1 &&
                                static_cast<int32_t>(__hip_atomic_load(
                                    &a.board->picked[l], __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_AGENT) - a.pass) >= 0) {
                                board_acquire();
                                int stop = 2;
                                for (int j = 0; j < a.items; ++j) {
                                    if (a.ids[j] == s_pre_id[job]) stop = 1;
                                }
                                s_stop = stop;
                            }
                            expert_barrier();
                            if (s_stop == 2) {
                                stopped = true;
                                break;
                            }
                        }
                        const int piece = blockIdx.x + r * kFetchGroups;
                        if (piece >= pieces) continue;
                        const uint32_t unit = static_cast<uint32_t>(piece) * kFetchBlock + i;
                        if (unit >= units) continue;
                        const uint64_t at = static_cast<uint64_t>(unit) * 16;
                        const uint4 v = *reinterpret_cast<const uint4*>(
                            s_pre_src[job] + layer.host_offset[part] + at);
                        *reinterpret_cast<uint4*>(
                            a.pre_region + a.scratch_stride * job + layer.offset[part] + at) = v;
                    }
                }
                if (stopped) break;
                ++done;
                expert_barrier();
                if (s_stop != 0) break; // the picks are in
            }
            board_release();
            expert_barrier();
            if (i == 0) {
                __hip_atomic_fetch_max(&a.board->spec_min[l],
                                       static_cast<uint64_t>(a.pass) << 8 | (255 - done),
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_fetch_add(&a.board->spec_gate[l], 1u, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        uint64_t t_picks = 0;
        if (i == 0) {
            const bool there = board_wait(&a.board->picked[l], a.pass, &a.board->lost,
                                          all, kFetchPolls);
            if (!there) __hip_atomic_store(a.late, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            s_copies = there ? 0 : -1;
            t_picks = wall_clock64();
        }
        expert_barrier();
        if (s_copies < 0) return;
        board_acquire();

        // The same experts in the same order as nano_expert_plan_kernel.
        s_id[i] = i < a.items ? a.ids[i] : 0xFFFFFFFFu;
        if (spec) {
            s_big[i] = 0;
            if (i < a.items) {
                const float p = a.probs[i];
                s_big[i] = spec_big(p, spec_row_sum(a.probs, i / a.used, a.used), i, a.used,
                                    a.min_weight);
            }
        }
        expert_barrier();
        uint64_t miss = 0;
        if (i < a.items) {
            int leader = 0;
            while (s_id[leader] != s_id[i]) ++leader;
            if (leader == i) {
                const uint64_t home = layer.table[s_id[i]];
                miss = home & 1 ? home : 0;
                if (miss != 0 && spec) {
                    // Only experts that the plan keeps are copied.
                    bool wanted = false;
                    for (int j = i; j < a.items && !wanted; ++j)
                        wanted = s_id[j] == s_id[i] && s_big[j] != 0;
                    if (!wanted) miss = 0;
                }
            }
        }
        s_miss[i] = miss;
        expert_barrier();
        if (i == 0) {
            int ready = 0;
            if (predicted) {
                // Every block has left the prefetch loop before the slots are read.
                if (!board_wait(&a.board->spec_gate[l], all, &a.board->lost, all, kFetchPolls)) {
                    __hip_atomic_store(a.late, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                const uint64_t v = __hip_atomic_load(&a.board->spec_min[l], __ATOMIC_ACQUIRE,
                                                     __HIP_MEMORY_SCOPE_AGENT);
                if (v >> 8 == a.pass) ready = 255 - static_cast<int>(v & 255);
                board_acquire();
            }
            int n = 0, near = 0;
            for (int j = 0; j < a.items; ++j) {
                if (s_miss[j] == 0 || n >= layer.scratch_slots) continue;
                s_src[n] = s_miss[j] & ~static_cast<uint64_t>(1);
                s_near[n] = 0;
                for (int q = 0; q < ready; ++q) {
                    if (s_pre_id[q] != s_id[j]) continue;
                    s_src[n] = a.pre_region + a.scratch_stride * q;
                    s_near[n] = 1;
                    ++near;
                    break;
                }
                ++n;
            }
            s_copies = n;
            if (a.stats_on != 0 && leader_block) {
                if (n > 0) {
                    board_add(&a.board->real_layers, 1);
                    board_add(&a.board->real_misses, n);
                    board_add(&a.board->served, near);
                }
                if (predicted) {
                    board_add(&a.board->listed, s_pre);
                    board_add(&a.board->ready, ready);
                }
            }
        }
        expert_barrier();

        const int copies = s_copies;
        for (int part = 0; part < 2; ++part) {
            const uint32_t units = layer.units[part];
            const int pieces = (units + kFetchBlock - 1) / kFetchBlock;
            for (int piece = blockIdx.x; piece < copies * pieces; piece += kFetchGroups) {
                const int job = piece / pieces;
                const uint32_t unit = static_cast<uint32_t>(piece % pieces) * kFetchBlock + i;
                if (unit >= units) continue;
                const uint64_t at = static_cast<uint64_t>(unit) * 16;
                const uint32_t from = s_near[job] ? layer.offset[part] : layer.host_offset[part];
                const uint4 v = *reinterpret_cast<const uint4*>(s_src[job] + from + at);
                *reinterpret_cast<uint4*>(
                    layer.scratch + a.scratch_stride * job + layer.offset[part] + at) = v;
            }
            board_release();
            expert_barrier();
            if (i == 0) {
                __hip_atomic_fetch_add(&a.board->copied[part][l], 1u, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (i == 0 && leader_block && a.stats_on != 0 && copies > 0 &&
            board_wait(&a.board->copied[1][l], all, &a.board->lost, all, kFetchPolls)) {
            board_add(&a.board->pick_ticks[l], wall_clock64() - t_picks);
            board_add(&a.board->pick_count[l], 1);
        }
        prev = l;
        expert_barrier();
    }
}

// Do two streams run at the same time?  One launch waits for the other's word.
__global__ void nano_fetch_probe_kernel(FetchBoard* board, uint32_t* seen) {
    if (threadIdx.x != 0) return;
    if (seen == nullptr) {
        __hip_atomic_store(&board->picked[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (board_wait(&board->picked[0], 1u, &board->lost, 1u, 5 * kFetchPolls)) {
        __hip_atomic_store(seen, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

} // namespace

extern "C" {

int32_t my_hip_nano_fetch_probe(void* board, uint32_t* seen, void* stream) {
    if (board == nullptr) return static_cast<int32_t>(hipErrorInvalidValue);
    FetchBoard* b = static_cast<FetchBoard*>(board);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (seen != nullptr) SWIK_LAUNCH_APART(nano_fetch_probe_kernel, dim3(1), dim3(32), s, b, seen);
    else hipLaunchKernelGGL(nano_fetch_probe_kernel, dim3(1), dim3(32), 0, s, b, seen);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_pass_fetch(
    void* board, uint32_t* late, const uint32_t* ids, uint64_t scratch_stride,
    int32_t items, uint32_t pass, int32_t n_layers,
    const uint64_t* const* tables, const uint32_t* shapes,
    const uint64_t* scratch_bases, const int32_t* scratch_slots,
    const float* probs, int32_t used, int32_t spec_mode, float min_weight, uint64_t pre_region,
    uint64_t pre_layers, int32_t pre_slots, int32_t pre_k, uint32_t stats_on, void* stream
) {
    if (board == nullptr || late == nullptr || ids == nullptr || scratch_stride == 0 || items <= 0 ||
        items > kFetchBlock || n_layers <= 0 ||
        (spec_mode != 0 && (probs == nullptr || used <= 0 || items % used != 0)) ||
        pre_k < 0 || pre_k > kPredMax ||
        (pre_k > 0 && (pre_region == 0 || pre_slots <= 0 || pre_slots > kPredMax)) ||
        n_layers > kBoardLayers || tables == nullptr || shapes == nullptr ||
        scratch_bases == nullptr || scratch_slots == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    PassFetchArgs a{};
    a.board = static_cast<FetchBoard*>(board);
    a.late = late;
    a.ids = ids;
    a.scratch_stride = scratch_stride;
    a.pass = pass;
    a.items = items;
    a.probs = probs;
    a.used = used;
    a.spec_mode = spec_mode;
    a.min_weight = min_weight;
    a.pre_region = pre_region;
    a.pre_layers = pre_layers;
    a.pre_slots = pre_slots;
    a.pre_k = pre_k;
    a.stats_on = stats_on;
    for (int32_t l = 0; l < n_layers; ++l) {
        const uint32_t* s = shapes + 4 * l;
        // Both layouts pad the matrices to 16 bytes.
        a.layer[l] = {tables[l], scratch_bases[l], {(s[0] + 15) / 16, (s[1] + 15) / 16},
                      {0, s[2]}, {0, s[3]}, scratch_slots[l]};
        if (tables[l] != nullptr &&
            (scratch_bases[l] == 0 || scratch_slots[l] <= 0 || scratch_slots[l] > kPlanCopies)) {
            return static_cast<int32_t>(hipErrorInvalidValue);
        }
    }
    SWIK_LAUNCH_APART(nano_pass_fetch_kernel, dim3(kFetchGroups), dim3(kFetchBlock),
                      static_cast<hipStream_t>(stream), a);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_expert_plan(
    const uint32_t* ids, const float* probs, const uint64_t* table, float* weights, void* plan,
    uint64_t scratch, uint64_t scratch_stride, int32_t scratch_slots, uint32_t down_offset,
    uint32_t host_down_offset, int32_t tokens, int32_t used, int32_t norm, float scale,
    const NanoSpecMiss* spec, void* stream
) {
    if (ids == nullptr || probs == nullptr || table == nullptr || weights == nullptr ||
        plan == nullptr || tokens <= 0 || used <= 0 || tokens * used > kPlanItems ||
        scratch_slots < 0 || scratch_slots > kPlanCopies || (scratch_slots > 0 && scratch == 0)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const bool use_spec = spec != nullptr && spec->mode != 0 && tokens > 1;
    if (use_spec &&
        (spec->mode < 1 || spec->mode > 3 || spec->down_out == nullptr || spec->d <= 0 ||
         spec->n_expert <= 0 || spec->n_expert > kSpecExperts ||
         (spec->mode == 3 && (spec->sel == nullptr || spec->prob_all == nullptr)))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    PlanArgs a{};
    a.ids = ids;
    a.probs = probs;
    a.table = table;
    a.weights = weights;
    a.plan = static_cast<ExpertPlan*>(plan);
    a.scratch = scratch;
    a.scratch_stride = scratch_stride;
    a.down_offset = down_offset;
    a.host_down_offset = host_down_offset;
    a.tokens = tokens;
    a.used = used;
    a.scratch_slots = scratch_slots;
    a.norm = norm;
    a.scale = scale;
    if (use_spec) {
        const SpecPlanArgs sa = {a, *spec};
        hipLaunchKernelGGL(nano_expert_plan_spec_kernel, dim3(1), dim3(kPlanItems), 0,
                           static_cast<hipStream_t>(stream), sa);
        return static_cast<int32_t>(hipGetLastError());
    }
    hipLaunchKernelGGL(nano_expert_plan_kernel, dim3(1), dim3(kPlanItems), 0,
                       static_cast<hipStream_t>(stream), a);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_expert_fetch(
    const void* plan, uint32_t bytes, uint32_t offset, uint32_t host_offset, void* stream
) {
    if (plan == nullptr || bytes == 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    // Both layouts pad the matrices to 16 bytes.
    const FetchArgs a = {static_cast<const ExpertPlan*>(plan), (bytes + 15) / 16, offset,
                         host_offset};
    hipLaunchKernelGGL(nano_expert_fetch_kernel, dim3(kFetchGroups), dim3(kFetchBlock), 0,
                       static_cast<hipStream_t>(stream), a);
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
