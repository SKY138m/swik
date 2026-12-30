// MoE router: scores of all experts for 1..8 tokens and the top-k, one launch.
//
// Same result, bit for bit, as nano_moe_router_logits_kernel +
// nano_moe_router_topk_kernel (decode) and nano_moe_router_scores_tile_kernel +
// nano_moe_router_topk_from_scores_kernel (verify): every score is one
// j = 0 .. n_embd-1 FMA chain.  That order fixes the lane count (one lane per
// expert, 16 waves in all), so the only way to use the memory bus is to keep
// many reads in flight per lane.  A lane holds a ring of 64-column groups and
// asks for the next group before it needs it; the activations are broadcast
// from a VGPR inside the FMA (DPP row_share), without LDS or barriers.
//
// The gate may be stored as bf16 when every weight is exactly a bf16 value;
// the products are then the same with half the bytes read.

#include "kernels.h"
#include "nano_wave.h"

#include <hip/hip_runtime.h>

namespace {

using namespace nano_wave;

constexpr int kDim = 3072;
constexpr int kCols = 64;               // columns per group
constexpr int kGroups = kDim / kCols;   // 48
constexpr int kMaxTokens = 8;
constexpr int kMaxExperts = 512;
constexpr int kLanes = 32;

struct RouterArgs {
    const float* x;          // [T][kDim]
    const void*  gate;       // [n_expert][kDim], f32 or bf16
    const float* bias;       // [n_expert]
    float*       sel;        // scratch [T][n_expert]
    float*       prob;       // scratch [T][n_expert]
    uint32_t*    done;       // zero before and after every launch
    float*       topk_probs; // [T][used]
    uint32_t*    topk_ids;   // [T][used]
    float*       host_probs; // optional second copy, host-visible
    uint32_t*    host_ids;
    int32_t      T;
    int32_t      n_expert;
    int32_t      used;
    int32_t      bias_on_logits;
};

// acc += w * (x of lane K in each 16-lane row), rounded once.  Written as the
// instruction itself, and volatile to keep program order: given the intrinsic,
// the compiler moves all broadcasts of a group ahead of the chain and spills.
template <int K>
__device__ __forceinline__ void fma_share(float& acc, float x, float w) {
#if defined(SB32_GFX12_ASM)
    asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:%c3 row_mask:0xf bank_mask:0xf"
        : "+v"(acc) : "v"(x), "v"(w), "n"(K));
#else
    acc = fmaf(__shfl(x, (threadIdx.x & 16) + K), w, acc);
#endif
}

// The two bf16 values of a word as f32, ordered like fma_share.
__device__ __forceinline__ float bf16_lo(uint32_t w) {
#if defined(SB32_GFX12_ASM)
    float f;
    asm volatile("v_lshlrev_b32_e32 %0, 16, %1" : "=v"(f) : "v"(w));
    return f;
#else
    return __uint_as_float(w << 16);
#endif
}

__device__ __forceinline__ float bf16_hi(uint32_t w) {
#if defined(SB32_GFX12_ASM)
    float f;
    asm volatile("v_and_b32_e32 %0, 0xffff0000, %1" : "=v"(f) : "v"(w));
    return f;
#else
    return __uint_as_float(w & 0xFFFF0000u);
#endif
}

template <bool kBf16, int MT>
struct Group {
    static constexpr int kWords = kBf16 ? kCols / 8 : kCols / 4; // 128-bit words
    uint4  g[kWords];
    float4 x[MT];

    __device__ __forceinline__ void fetch(
        const uint8_t* gate_row, const float* const* xt, int group
    ) {
        const uint4* p = reinterpret_cast<const uint4*>(gate_row) + group * kWords;
#pragma unroll
        for (int i = 0; i < kWords; ++i) g[i] = p[i];
        const int col4 = group * (kCols / 4) + (threadIdx.x & 15);
#pragma unroll
        for (int t = 0; t < MT; ++t) x[t] = reinterpret_cast<const float4*>(xt[t])[col4];
    }

    template <int W>
    __device__ __forceinline__ uint32_t word() const {
        const uint4 v = g[W / 4];
        return (W & 3) == 0 ? v.x : (W & 3) == 1 ? v.y : (W & 3) == 2 ? v.z : v.w;
    }

    // Column C of every token.
    template <int C>
    __device__ __forceinline__ void column(float* acc, float w) const {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float v = (C & 3) == 0 ? x[t].x : (C & 3) == 1 ? x[t].y
                          : (C & 3) == 2 ? x[t].z : x[t].w;
            fma_share<C / 4>(acc[t], v, w);
        }
    }

    // bf16: the next word is expanded between the FMAs of the current one, so
    // no FMA waits for its weight.
    template <int W>
    __device__ __forceinline__ void words(float* acc, float lo, float hi) const {
        if constexpr (2 * W + 2 < kCols) {
            const uint32_t w = word<W + 1>();
            const float next_lo = bf16_lo(w);
            column<2 * W>(acc, lo);
            const float next_hi = bf16_hi(w);
            column<2 * W + 1>(acc, hi);
            words<W + 1>(acc, next_lo, next_hi);
        } else {
            column<2 * W>(acc, lo);
            column<2 * W + 1>(acc, hi);
        }
    }

    template <int C>
    __device__ __forceinline__ void columns(float* acc) const {
        column<C>(acc, __uint_as_float(word<C>()));
        if constexpr (C + 1 < kCols) columns<C + 1>(acc);
    }

    __device__ __forceinline__ void eat(float* acc) const {
        if constexpr (kBf16) {
            const uint32_t w = word<0>();
            words<0>(acc, bf16_lo(w), bf16_hi(w));
        } else {
            columns<0>(acc);
        }
    }
};

// Top-k of one token by one wave: (score, then smaller id).  NaN marks the
// slots that must not win, those past the last expert and those already
// chosen: fmaxf skips it and it equals nothing.  An expert whose own score is
// NaN counts as -infinity, so every step finds a valid new id.
__device__ __forceinline__ void top_k(const RouterArgs& a, int token) {
    const int lane = threadIdx.x & 31;
    const size_t row = static_cast<size_t>(token) * a.n_expert;
    constexpr int kRows = kMaxExperts / kLanes;
    float v[kRows];
#pragma unroll
    for (int k = 0; k < kRows; ++k) {
        const int id = k * kLanes + lane;
        const float score = a.sel[row + (id < a.n_expert ? id : 0)];
        v[k] = id >= a.n_expert ? NAN : score == score ? score : -INFINITY;
    }
    for (int step = 0; step < a.used; ++step) {
        float m[kRows / 2];
#pragma unroll
        for (int k = 0; k < kRows / 2; ++k) m[k] = fmaxf(v[k], v[k + kRows / 2]);
        float best = fmaxf(fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3])),
                           fmaxf(fmaxf(m[4], m[5]), fmaxf(m[6], m[7])));
        best = fmaxf(best, swap8f<4>(best));
        best = fmaxf(best, swap8f<2>(best));
        best = fmaxf(best, swap8f<1>(best));
        best = fmaxf(best, swap_by8f(best));
        best = fmaxf(best, swap16f(best));
        // Lowest id with that score: lowest row first, then lowest lane.
        int win = -1;
#pragma unroll
        for (int k = kRows - 1; k >= 0; --k) {
            const uint32_t hit = static_cast<uint32_t>(__ballot(v[k] == best));
            if (hit != 0u) win = k * kLanes + __builtin_ctz(hit);
        }
#pragma unroll
        for (int k = 0; k < kRows; ++k) {
            if (win == k * kLanes + lane) v[k] = NAN;
        }
        if (lane == 0) {
            const float p = a.prob[row + win];
            const size_t at = static_cast<size_t>(token) * a.used + step;
            a.topk_ids[at] = static_cast<uint32_t>(win);
            a.topk_probs[at] = p;
            if (a.host_ids != nullptr) {
                a.host_ids[at] = static_cast<uint32_t>(win);
                a.host_probs[at] = p;
            }
        }
    }
}

template <bool kBf16, int MT>
__global__ void __launch_bounds__(kLanes) nano_router_kernel(const RouterArgs a) {
    constexpr int kRing = kBf16 ? 3 : 2;
    static_assert(kGroups % 3 == 0 && kGroups % 2 == 0, "ring must divide the groups");
    const int expert = blockIdx.x * kLanes + (threadIdx.x & 31);
    // Lanes past the last expert repeat it and store nothing.
    const int row = expert < a.n_expert ? expert : a.n_expert - 1;
    const uint8_t* gate_row = reinterpret_cast<const uint8_t*>(a.gate) +
        static_cast<size_t>(row) * kDim * (kBf16 ? 2 : 4);
    const float* xt[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        xt[t] = a.x + static_cast<size_t>(t < a.T ? t : a.T - 1) * kDim;
    }

    Group<kBf16, MT> ring[kRing];
#pragma unroll
    for (int s = 0; s < kRing; ++s) ring[s].fetch(gate_row, xt, s);
    const float bias = a.bias[row];

    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
    for (int i = kRing; i < kGroups; i += kRing) {
#pragma unroll
        for (int s = 0; s < kRing; ++s) {
            ring[s].eat(acc);
            ring[s].fetch(gate_row, xt, i + s);
        }
    }
#pragma unroll
    for (int s = 0; s < kRing; ++s) ring[s].eat(acc);

    if (expert < a.n_expert) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= a.T) continue;
            const float p = 1.0f / (1.0f + expf(-acc[t]));
            const size_t at = static_cast<size_t>(t) * a.n_expert + expert;
            a.prob[at] = p;
            a.sel[at] = (a.bias_on_logits ? acc[t] : p) + bias;
        }
    }

    // The workgroup that finishes last picks the experts.  Nobody waits, so
    // this needs no forward-progress guarantee between workgroups.
    const uint32_t groups = gridDim.x;
    uint32_t before = 0u;
    // The fences around the counter cover the stores and loads of every lane.
    __threadfence();
    if ((threadIdx.x & 31) == 0) {
        before = __hip_atomic_fetch_add(a.done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    before = sb32::first_lane(before);
    if (before + 1u != groups) return;
    __threadfence();
    for (int t = 0; t < a.T; ++t) top_k(a, t);
    if (a.host_ids != nullptr) __threadfence_system();
    if ((threadIdx.x & 31) == 0) {
        __hip_atomic_store(a.done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

} // namespace

extern "C" {

int32_t my_hip_nano_router_f32(
    const float* x,
    const void*  gate,
    int32_t      gate_bf16,
    const float* bias,
    float*       scratch_sel,
    float*       scratch_prob,
    uint32_t*    scratch_done,
    float*       topk_probs,
    uint32_t*    topk_ids,
    float*       host_probs,
    uint32_t*    host_ids,
    int32_t      tokens,
    int32_t      n_embd,
    int32_t      n_expert,
    int32_t      used,
    int32_t      bias_on_logits,
    void*        stream
) {
    if (x == nullptr || gate == nullptr || bias == nullptr || scratch_sel == nullptr ||
        scratch_prob == nullptr || scratch_done == nullptr || topk_probs == nullptr ||
        topk_ids == nullptr || (host_probs == nullptr) != (host_ids == nullptr) ||
        tokens <= 0 || n_embd != kDim || n_expert <= 0 || n_expert > kMaxExperts ||
        used <= 0 || used > n_expert) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid((n_expert + kLanes - 1) / kLanes), block(kLanes);
    for (int32_t first = 0; first < tokens; first += kMaxTokens) {
        const int32_t part = tokens - first < kMaxTokens ? tokens - first : kMaxTokens;
        const size_t scores = static_cast<size_t>(first) * n_expert;
        const size_t picks = static_cast<size_t>(first) * used;
        const RouterArgs a = {
            x + static_cast<size_t>(first) * n_embd, gate, bias,
            scratch_sel + scores, scratch_prob + scores, scratch_done,
            topk_probs + picks, topk_ids + picks,
            host_probs ? host_probs + picks : nullptr,
            host_ids ? host_ids + picks : nullptr,
            part, n_expert, used, bias_on_logits};
#define SWIK_ROUTER(MT) \
        if (gate_bf16) hipLaunchKernelGGL((nano_router_kernel<true, MT>), grid, block, 0, s, a); \
        else hipLaunchKernelGGL((nano_router_kernel<false, MT>), grid, block, 0, s, a);
        if (part == 1) { SWIK_ROUTER(1) }
        else if (part == 2) { SWIK_ROUTER(2) }
        else if (part <= 4) { SWIK_ROUTER(4) }
        else { SWIK_ROUTER(8) }
#undef SWIK_ROUTER
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int32_t>(e);
    }
    return static_cast<int32_t>(hipSuccess);
}

} // extern "C"
