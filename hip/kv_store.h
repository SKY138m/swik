#pragma once

// Storage of one attention layer's KV cache.  `k_cache` / `v_cache` hold F32,
// Q8 or Q4 elements; the quantized formats keep one FP16 scale per 32 elements
// in separate buffers.  `cap > 0` makes the cache a ring of `cap` positions.

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "prefetch.h"

#define SWIK_KV_F32 0
#define SWIK_KV_Q8 1
#define SWIK_KV_Q4 2

struct KvLayout {
    uint16_t* k_scale; // null for F32
    uint16_t* v_scale;
    int32_t   fmt;
    int32_t   cap;     // 0 = one slot per position
};

// Layout the next launches use; F32 without a ring unless a caller set it.
extern thread_local KvLayout swik_kv_layout;

// Launch `kernel<FMT>` for the current layout.
#define SWIK_KV_LAUNCH(kernel, ...)                                              \
    do {                                                                         \
        switch (swik_kv_layout.fmt) {                                            \
            case SWIK_KV_Q8: hipLaunchKernelGGL(kernel<SWIK_KV_Q8>, __VA_ARGS__); break; \
            case SWIK_KV_Q4: hipLaunchKernelGGL(kernel<SWIK_KV_Q4>, __VA_ARGS__); break; \
            default:         hipLaunchKernelGGL(kernel<SWIK_KV_F32>, __VA_ARGS__); break; \
        }                                                                        \
    } while (0)

// The same for `kernel<FMT, RING>`, whose full-length F32 version has no code
// for rings.
#define SWIK_KV_LAUNCH_ROWS(kernel, ...)                                         \
    do {                                                                         \
        switch (swik_kv_layout.fmt) {                                            \
            case SWIK_KV_Q8: hipLaunchKernelGGL((kernel<SWIK_KV_Q8, true>), __VA_ARGS__); break; \
            case SWIK_KV_Q4: hipLaunchKernelGGL((kernel<SWIK_KV_Q4, true>), __VA_ARGS__); break; \
            default:                                                             \
                if (swik_kv_layout.cap > 0) {                                    \
                    hipLaunchKernelGGL((kernel<SWIK_KV_F32, true>), __VA_ARGS__); \
                } else {                                                         \
                    hipLaunchKernelGGL((kernel<SWIK_KV_F32, false>), __VA_ARGS__); \
                }                                                                \
        }                                                                        \
    } while (0)

__device__ __forceinline__ int swik_kv_slot(const KvLayout& kv, int pos) {
    return kv.cap > 0 ? pos % kv.cap : pos;
}

// A slot that may be up to one ring too far.
__device__ __forceinline__ int swik_kv_wrap(const KvLayout& kv, int slot) {
    return kv.cap > 0 && slot >= kv.cap ? slot - kv.cap : slot;
}

// Fetch the round of `rows` positions after the one at `first` ahead of its use: 4 KB
// of K and V for each wave, if they lie before `end`.  `slot` is that of `first`.
template <int FMT, bool RING>
__device__ __forceinline__ void swik_kv_prefetch(
    const float* k_cache, const float* v_cache, const KvLayout& kv, int stride, int slot, int first, int end, int rows, int wave
) {
    constexpr int kUnit = FMT == SWIK_KV_F32 ? 1 : FMT == SWIK_KV_Q8 ? 4 : 8; // elements per float
    const int    share = wave * 1024, row = stride / kUnit;
    size_t       next  = static_cast<size_t>(first + rows) * row + share;
    if (share >= rows * row || next + 1024 > static_cast<size_t>(end) * row) return;
    if constexpr (RING) {
        next = static_cast<size_t>(swik_kv_wrap(kv, slot + rows)) * row + share;
        const size_t all = static_cast<size_t>(kv.cap) * row;
        if (kv.cap > 0 && next >= all) next -= all;
        if (kv.cap > 0 && next + 1024 > all) return;
    }
    swik_prefetch::data(k_cache + next);
    swik_prefetch::data(v_cache + next);
}

// Where element `elem` is, a multiple of 8.
template <int FMT>
__device__ __forceinline__ const float* swik_kv_at(const float* data, size_t elem) {
    return data + elem / (FMT == SWIK_KV_F32 ? 1 : FMT == SWIK_KV_Q8 ? 4 : 8);
}

// Elements `elem .. elem+3`; `elem` is a multiple of 4.
template <int FMT>
__device__ __forceinline__ float4 swik_kv_load4(const float* data, const uint16_t* scale, size_t elem) {
    if constexpr (FMT == SWIK_KV_Q8) {
        const uint32_t w = reinterpret_cast<const uint32_t*>(data)[elem >> 2];
        const float d = static_cast<float>(__builtin_bit_cast(_Float16, scale[elem >> 5]));
        return float4{
            d * static_cast<float>(static_cast<int8_t>(w)),
            d * static_cast<float>(static_cast<int8_t>(w >> 8)),
            d * static_cast<float>(static_cast<int8_t>(w >> 16)),
            d * static_cast<float>(static_cast<int8_t>(w >> 24))};
    } else if constexpr (FMT == SWIK_KV_Q4) {
        const uint32_t h = reinterpret_cast<const uint16_t*>(data)[elem >> 2];
        const float d = static_cast<float>(__builtin_bit_cast(_Float16, scale[elem >> 5]));
        return float4{
            d * static_cast<float>(static_cast<int>(h & 15u) - 8),
            d * static_cast<float>(static_cast<int>((h >> 4) & 15u) - 8),
            d * static_cast<float>(static_cast<int>((h >> 8) & 15u) - 8),
            d * static_cast<float>(static_cast<int>((h >> 12) & 15u) - 8)};
    } else {
        return *reinterpret_cast<const float4*>(data + elem);
    }
}

// The value of largest magnitude; ties take the positive one, so that every lane
// of a block picks the same sign.
__device__ __forceinline__ float swik_kv_most(float a, float b) {
    return (fabsf(b) > fabsf(a) || (fabsf(b) == fabsf(a) && b > a)) ? b : a;
}

__device__ __forceinline__ float swik_kv_most(float a, const float4& v) {
    return swik_kv_most(a, swik_kv_most(swik_kv_most(v.x, v.y), swik_kv_most(v.z, v.w)));
}

// The scale of a block.  Q4 as in GGML Q4_0: the extreme value maps to -8.
template <int FMT>
__device__ __forceinline__ _Float16 swik_kv_scale(float most) {
    return static_cast<_Float16>(FMT == SWIK_KV_Q4 ? most * (-1.0f / 8.0f) : fabsf(most) * (1.0f / 127.0f));
}

// The codes of elements `elem .. elem+3` of a block with scale `hd`.
template <int FMT>
__device__ __forceinline__ void swik_kv_put4(float* data, size_t elem, const float4& v, _Float16 hd) {
    const float d = static_cast<float>(hd);
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    const auto q = [&](float x) __attribute__((always_inline)) -> uint32_t {
        const int r = static_cast<int>(rintf(x * id));
        if constexpr (FMT == SWIK_KV_Q4) {
            return static_cast<uint32_t>((r < -8 ? -8 : (r > 7 ? 7 : r)) + 8);
        } else {
            return static_cast<uint32_t>(r < -127 ? -127 : (r > 127 ? 127 : r)) & 0xffu;
        }
    };
    if constexpr (FMT == SWIK_KV_Q4) {
        reinterpret_cast<uint16_t*>(data)[elem >> 2] =
            static_cast<uint16_t>(q(v.x) | (q(v.y) << 4) | (q(v.z) << 8) | (q(v.w) << 12));
    } else {
        reinterpret_cast<uint32_t*>(data)[elem >> 2] = q(v.x) | (q(v.y) << 8) | (q(v.z) << 16) | (q(v.w) << 24);
    }
}

// Write elements `elem .. elem+3`.  For the quantized formats all 32 lanes of a
// wave must call this together with `elem = base + lane * 4`, `base` a multiple
// of 128: lanes 8k..8k+7 share one scale.
template <int FMT>
__device__ __forceinline__ void swik_kv_store4(float* data, uint16_t* scale, size_t elem, float4 v) {
    if constexpr (FMT == SWIK_KV_F32) {
        *reinterpret_cast<float4*>(data + elem) = v;
    } else {
        float most = swik_kv_most(0.0f, v);
        most = swik_kv_most(most, __shfl_xor(most, 1));
        most = swik_kv_most(most, __shfl_xor(most, 2));
        most = swik_kv_most(most, __shfl_xor(most, 4));
        const _Float16 d = swik_kv_scale<FMT>(most);
        swik_kv_put4<FMT>(data, elem, v, d);
        if ((threadIdx.x & 7) == 0) scale[elem >> 5] = __builtin_bit_cast(uint16_t, d);
    }
}
