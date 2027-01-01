#pragma once

// Storage of one attention layer's KV cache.  `k_cache` / `v_cache` hold F32,
// Q8 or Q4 elements; the quantized formats keep one FP16 scale per 32 elements
// in separate buffers.  `cap > 0` makes the cache a ring of `cap` positions.

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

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

#if defined(__HIPCC__)
__device__ __forceinline__ int swik_kv_slot(const KvLayout& kv, int pos) {
    return kv.cap > 0 ? pos % kv.cap : pos;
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

// Write elements `elem .. elem+3`.  For the quantized formats all 32 lanes of a
// wave must call this together with `elem = base + lane * 4`, `base` a multiple
// of 128: lanes 8k..8k+7 share one scale.
template <int FMT>
__device__ __forceinline__ void swik_kv_store4(float* data, uint16_t* scale, size_t elem, float4 v) {
    if constexpr (FMT == SWIK_KV_F32) {
        *reinterpret_cast<float4*>(data + elem) = v;
    } else {
        // Value of largest magnitude in the block; ties take the positive one so
        // that every lane picks the same sign.
        auto pick = [](float a, float b) {
            return (fabsf(b) > fabsf(a) || (fabsf(b) == fabsf(a) && b > a)) ? b : a;
        };
        float mx = pick(pick(v.x, v.y), pick(v.z, v.w));
        mx = pick(mx, __shfl_xor(mx, 1));
        mx = pick(mx, __shfl_xor(mx, 2));
        mx = pick(mx, __shfl_xor(mx, 4));
        // Q4 as in GGML Q4_0: the extreme value maps to -8.
        const float want = (FMT == SWIK_KV_Q4) ? mx * (-1.0f / 8.0f) : fabsf(mx) * (1.0f / 127.0f);
        const _Float16 hd = static_cast<_Float16>(want);
        const float d = static_cast<float>(hd);
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        auto q = [&](float x) {
            const int r = static_cast<int>(rintf(x * id));
            if constexpr (FMT == SWIK_KV_Q4) {
                return static_cast<uint32_t>((r < -8 ? -8 : (r > 7 ? 7 : r)) + 8);
            } else {
                return static_cast<uint32_t>(r < -127 ? -127 : (r > 127 ? 127 : r)) & 0xffu;
            }
        };
        if constexpr (FMT == SWIK_KV_Q4) {
            reinterpret_cast<uint16_t*>(data)[elem >> 2] = static_cast<uint16_t>(
                q(v.x) | (q(v.y) << 4) | (q(v.z) << 8) | (q(v.w) << 12));
        } else {
            reinterpret_cast<uint32_t*>(data)[elem >> 2] =
                q(v.x) | (q(v.y) << 8) | (q(v.z) << 16) | (q(v.w) << 24);
        }
        if ((threadIdx.x & 7) == 0) {
            scale[elem >> 5] = __builtin_bit_cast(uint16_t, hd);
        }
    }
}
#endif
