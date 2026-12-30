// Wave32 helpers shared by the fused Nano kernels.
#pragma once

#include "quant_sb32.h"

#include <math.h>

namespace nano_wave {

using sb32::Q81;
using sb32::swap8;
using sb32::swap8f;

// Workgroup barrier that orders LDS only.  __syncthreads() is a full fence: on
// gfx12 it also waits for outstanding VRAM stores and drops the L0/L1 caches,
// which a kernel that only shares LDS between its waves does not need.
__device__ __forceinline__ void lds_barrier() {
#if defined(SB32_GFX12_ASM)
    // Spelled out: some LLVM versions emit no wait for a "local" release fence
    // on gfx12 (fixed in llvm-project #159282).
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Value of lane ^ 16 and lane ^ 8 (one ALU op each; __shfl_xor goes through LDS).
__device__ __forceinline__ uint32_t swap16(uint32_t v) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, true, false);
#else
    return __shfl_xor(v, 16);
#endif
}

__device__ __forceinline__ uint32_t swap_by8(uint32_t v) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_permlane16(v, v, 0xFEDCBA98u, 0x76543210u, true, false);
#else
    return __shfl_xor(v, 8);
#endif
}

__device__ __forceinline__ float swap16f(float v) {
    return __uint_as_float(swap16(__float_as_uint(v)));
}
__device__ __forceinline__ float swap_by8f(float v) {
    return __uint_as_float(swap_by8(__float_as_uint(v)));
}

// Sum over the wave, distance 16 first: the order of the older kernels'
// __shfl_xor reductions, so the bits match.
__device__ __forceinline__ float sum_wave_16_to_1(float v) {
    v = v + swap16f(v);
    v = v + swap_by8f(v);
    return sb32::add_xor1f(sb32::add_xor2f(sb32::add_xor4f(v)));
}

template <int K>
__device__ __forceinline__ double swap8d(double v) {
    uint2 u;
    __builtin_memcpy(&u, &v, 8);
    u.x = swap8<K>(u.x);
    u.y = swap8<K>(u.y);
    __builtin_memcpy(&v, &u, 8);
    return v;
}

__device__ __forceinline__ double sum_wave_f64(double v) {
    uint2 u;
    __builtin_memcpy(&u, &v, 8);
    u.x = swap16(u.x);
    u.y = swap16(u.y);
    double o;
    __builtin_memcpy(&o, &u, 8);
    v += o;
    __builtin_memcpy(&u, &v, 8);
    u.x = swap_by8(u.x);
    u.y = swap_by8(u.y);
    __builtin_memcpy(&o, &u, 8);
    v += o;
    v += swap8d<4>(v);
    v += swap8d<2>(v);
    v += swap8d<1>(v);
    return v;
}

__device__ __forceinline__ int32_t q81_code(float v, float inv_d) {
    int32_t q = __float2int_rn(v * inv_d);
    q = q > 127 ? 127 : q;
    return q < -127 ? -127 : q;
}

__device__ __forceinline__ uint32_t pack4(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (static_cast<uint32_t>(a) & 0xFFu) | ((static_cast<uint32_t>(b) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(c) & 0xFFu) << 16) | (static_cast<uint32_t>(d) << 24);
}

// Q8_1 block from 8 neighboring lanes with four values each.  Same formula as
// quantize_q8_1_f32_kernel (max, integer sum: any order gives the same bits).
__device__ __forceinline__ void store_q81_vec4(Q81* out, const float4 v) {
    const int i = threadIdx.x & 7;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, swap8f<4>(amax));
    amax = fmaxf(amax, swap8f<2>(amax));
    amax = fmaxf(amax, swap8f<1>(amax));
    const float d = amax / 127.0f;
    const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int32_t a = q81_code(v.x, inv_d), b = q81_code(v.y, inv_d);
    const int32_t c = q81_code(v.z, inv_d), e = q81_code(v.w, inv_d);
    const int32_t sum = sb32::sum8(a + b + c + e);
    out->q[i] = static_cast<int32_t>(pack4(a, b, c, e));
    if (i == 0) {
        float2 h;
        h.x = d;
        h.y = d * static_cast<float>(sum);
        *reinterpret_cast<float2*>(out) = h;
    }
}

// Q8_1 block from the 32 lanes of a wave with one value each.
__device__ __forceinline__ void store_q81_lanes(Q81* out, float v) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(v);
    amax = fmaxf(amax, swap16f(amax));
    amax = fmaxf(amax, swap_by8f(amax));
    amax = fmaxf(amax, swap8f<4>(amax));
    amax = fmaxf(amax, swap8f<2>(amax));
    amax = fmaxf(amax, swap8f<1>(amax));
    const float d = amax / 127.0f;
    const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int32_t q = q81_code(v, inv_d);
    int32_t sum = sb32::sum8(q);
    sum += static_cast<int32_t>(swap_by8(static_cast<uint32_t>(sum)));
    sum += static_cast<int32_t>(swap16(static_cast<uint32_t>(sum)));
    // Bytes of 4 neighboring lanes, OR-ed together inside the group of four.
    uint32_t w = (static_cast<uint32_t>(q) & 0xFFu) << (8 * (lane & 3));
    w |= swap8<1>(w);
    w |= swap8<2>(w);
    if ((lane & 3) == 0) out->q[lane >> 2] = static_cast<int32_t>(w);
    if (lane == 0) {
        float2 h;
        h.x = d;
        h.y = d * static_cast<float>(sum);
        *reinterpret_cast<float2*>(out) = h;
    }
}

} // namespace nano_wave
