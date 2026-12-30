// Shared decode step of the 32-weights-per-lane GEMV kernels.
//
// A 256-weight superblock is eight sub-blocks of 32 weights.  One lane owns one
// sub-block, so a wave covers four superblocks per loop step:
//   - four superblocks are in flight per wave instead of one, so a wave that
//     waits for VRAM waits once per ~330-540 bytes instead of once per 66-136;
//   - scales, signs and activation headers are read once per 32 weights
//     instead of once per 8, and the integer dot runs over all 32 weights
//     before the single int -> float conversion.
#pragma once

#include "kernels.h"
#include "quant_tables.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace sb32 {

enum : int32_t {
    kQ8_0 = 8, kQ2_K = 10, kQ3_K = 11, kQ4_K = 12, kIQ2_XXS = 16, kIQ2_XS = 17,
    kIQ3_XXS = 18, kIQ1_S = 19, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23,
    kIQ1_M = 29, kQ2_0 = 42, kRP2_IQ1 = 50,
};

constexpr int block_bytes(int32_t qt) {
    switch (qt) {
        case kQ8_0: return 34;    case kQ2_K: return 84;    case kQ3_K: return 110;
        case kQ4_K: return 144;   case kIQ2_XXS: return 66; case kIQ2_XS: return 74;
        case kIQ3_XXS: return 98; case kIQ1_S: return 50;   case kIQ3_S: return 110;
        case kIQ2_S: return 82;   case kIQ4_XS: return 136; case kIQ1_M: return 56;
        case kQ2_0: return 18;    case kRP2_IQ1: return 100;
        default: return 0;
    }
}

// Sub-blocks of 32 weights per storage block.
constexpr int block_subs(int32_t qt) { return qt == kQ8_0 ? 1 : (qt == kQ2_0 ? 2 : 8); }

// Two integer scales per sub-block (16 weights each) instead of one.
constexpr bool two_scales(int32_t qt) {
    return qt == kIQ2_S || qt == kIQ2_XS || qt == kIQ1_M || qt == kQ3_K || qt == kQ2_K;
}

// Constant factor that the integer scales leave out.
constexpr float scale_unit(int32_t qt) {
    return (qt == kIQ2_S || qt == kIQ2_XS || qt == kIQ2_XXS || qt == kIQ1_S ||
            qt == kIQ1_M || qt == kRP2_IQ1) ? 0.125f
         : (qt == kIQ3_XXS) ? 0.25f : 1.0f;
}

// LDS bytes of the lookup table of a format.
constexpr int lut_bytes(int32_t qt) {
    return qt == kIQ2_S ? 8192 : (qt == kIQ2_XS || qt == kIQ1_S || qt == kIQ1_M) ? 4096
         : (qt == kIQ2_XXS || qt == kIQ3_S) ? 2048
         : (qt == kIQ3_XXS || qt == kQ2_0) ? 1024 : 0;
}

// Inline assembly only in the device pass for gfx12.
#if defined(__AMDGCN__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define SB32_GFX12_ASM 1
#endif

template <typename T>
__device__ __forceinline__ T rd(const uint8_t* p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));
    return v;
}

__device__ __forceinline__ float rd_f16(const uint8_t* p) {
    const uint16_t bits = rd<uint16_t>(p);
    __half h;
    __builtin_memcpy(&h, &bits, 2);
    return __half2float(h);
}

__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    for (int i = 0; i < 32; i += 8) {
        c += static_cast<int32_t>(static_cast<int8_t>(a >> i)) *
             static_cast<int32_t>(static_cast<int8_t>(b >> i));
    }
    return c;
#endif
}

// Byte lookup: selector bytes 0..3 pick from `lo`, 4..7 from `hi`, 0x0C gives
// 0x00 and 0x0D..0xFF give 0xFF.
__device__ __forceinline__ uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    const uint64_t t = (static_cast<uint64_t>(hi) << 32) | lo;
    uint32_t r = 0;
    for (int i = 0; i < 32; i += 8) {
        const uint32_t s = (sel >> i) & 0xFFu;
        const uint32_t v = s < 8 ? static_cast<uint32_t>(t >> (8 * s)) & 0xFFu
                                 : (s == 12 ? 0u : 0xFFu);
        r |= v << i;
    }
    return r;
#endif
}

// Products of values that fit in 24 bits (full rate, unlike mul_lo_u32).
__device__ __forceinline__ uint32_t mul24(uint32_t a, uint32_t b) {
    return (a & 0xFFFFFFu) * (b & 0xFFFFFFu);
}

__device__ __forceinline__ int32_t mul24s(int32_t a, int32_t b) {
    // The compiler picks v_mul_i32_i24 once it sees both sign extensions.  The
    // left shifts are unsigned: C++17 leaves them undefined for negative values.
    const int32_t x = static_cast<int32_t>(static_cast<uint32_t>(a) << 8) >> 8;
    const int32_t y = static_cast<int32_t>(static_cast<uint32_t>(b) << 8) >> 8;
    return x * y;
}

// 8 sign bits and 8 magnitude bytes -> 8 signed bytes, without a table.
__device__ __forceinline__ void sign_pair_s8(
    uint32_t sg, uint32_t g_lo, uint32_t g_hi, int32_t& w_lo, int32_t& w_hi
) {
    const uint32_t p = mul24(sg & 0x7Fu, 0x204081u);
    const uint32_t add_lo = p & 0x01010101u;
    const uint32_t add_hi = ((p >> 4) & 0x00010101u) | ((sg >> 7) << 24);
    w_lo = static_cast<int32_t>((g_lo ^ iq_sign_xor_mask(add_lo)) + add_lo);
    w_hi = static_cast<int32_t>((g_hi ^ iq_sign_xor_mask(add_hi)) + add_hi);
}

// Spread the four 2-bit fields of a byte into the low bits of four bytes.
__device__ __forceinline__ uint32_t spread2(uint32_t b) {
    b = (b | (b << 12)) & 0x000F000Fu;
    return (b | (b << 6)) & 0x03030303u;
}

// IQ1 weights are (g + delta) * scale with g in {-1, 0, 1} and delta = +-1/8.
// 8 * (g + delta) is an integer in {-9, -7, -1, 1, 7, 9}, so one byte dot
// replaces the grid dot, the activation sum and two float operations.
// code: 0 -> g=0, 1 -> g=1, 3 -> g=-1.
__device__ __forceinline__ uint32_t iq1_bytes(uint32_t code4, bool negative_delta) {
    const uint32_t sel = code4 | (negative_delta ? 0x04040404u : 0u);
    return perm(0xF70007FFu, 0xF9000901u, sel);
}

struct Weights32 {
    int32_t w[8];
    int32_t l0, l1; // integer scales of weights 0..15 and 16..31
    float   d;      // block scale (RP2_IQ1: scale of weights 0..15)
    float   d1;     // RP2_IQ1: scale of weights 16..31; K-quants: minus the min
    int32_t m0, m1; // Q2_K / Q4_K min scales
};

// Fill the workgroup's lookup table.  256 threads, one barrier afterwards.
__device__ __forceinline__ void fill_lut(int32_t qt, uint64_t* lut) {
    const int tid = threadIdx.x;
    uint32_t* u32 = reinterpret_cast<uint32_t*>(lut);
    switch (qt) {
        case kIQ2_S:
            // One 256-bit read per thread instead of four 64-bit reads.
            for (int i = 0; i < 4; ++i) lut[tid * 4 + i] = iq2s_grid[tid * 4 + i];
            break;
        case kIQ2_XS:
            for (int i = 0; i < 2; ++i) lut[tid * 2 + i] = iq2xs_grid[tid * 2 + i];
            break;
        case kIQ2_XXS: lut[tid] = iq2xxs_grid[tid]; break;
        case kIQ3_S:
            for (int i = 0; i < 2; ++i) u32[tid * 2 + i] = iq3s_grid[tid * 2 + i];
            break;
        case kIQ3_XXS: u32[tid] = iq3xxs_grid[tid]; break;
        case kIQ1_S:
        case kIQ1_M: {
            const uint64_t* src = reinterpret_cast<const uint64_t*>(iq1s_grid_2bit);
            for (int i = 0; i < 2; ++i) lut[tid * 2 + i] = src[tid * 2 + i];
            break;
        }
        case kQ2_0:
            u32[tid] = perm(0u, 0x020100FFu, spread2(static_cast<uint32_t>(tid)));
            break;
        default: break;
    }
}

// Decode sub-block `i` (0..7) of the block at `b`.
template <int QT>
__device__ __forceinline__ Weights32 decode(const uint8_t* b, int i, const uint64_t* lut) {
    Weights32 r;
    r.l0 = r.l1 = 1;
    r.m0 = r.m1 = 0;
    r.d1 = 0.0f;
    const uint32_t* u32 = reinterpret_cast<const uint32_t*>(lut);
    if constexpr (QT == kIQ3_S) {
        r.d = rd_f16(b);
        const uint32_t sc = b[106 + (i >> 1)];
        r.l0 = static_cast<int32_t>(((sc >> (4 * (i & 1))) & 15u) * 2u + 1u);
        const uint32_t qh = b[66 + i];
        const uint32_t sg4 = rd<uint32_t>(b + 74 + 4 * i);
        const uint2 qs = rd<uint2>(b + 2 + 8 * i);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = (l < 2 ? qs.x : qs.y) >> (16 * (l & 1));
            const uint32_t g1 = u32[(q & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = u32[((q >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 256u)];
            sign_pair_s8((sg4 >> (8 * l)) & 0xFFu, g1, g2, r.w[2 * l], r.w[2 * l + 1]);
        }
    } else if constexpr (QT == kIQ3_XXS) {
        r.d = rd_f16(b);
        const uint32_t aux = rd<uint32_t>(b + 66 + 4 * i);
        r.l0 = static_cast<int32_t>((aux >> 28) * 2u + 1u);
        const uint2 qs = rd<uint2>(b + 2 + 8 * i);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = (l < 2 ? qs.x : qs.y) >> (16 * (l & 1));
            iq_sign_pair_from_s7((aux >> (7 * l)) & 127u, u32[q & 0xFFu],
                                 u32[(q >> 8) & 0xFFu], r.w[2 * l], r.w[2 * l + 1]);
        }
    } else if constexpr (QT == kIQ2_S) {
        r.d = rd_f16(b);
        const uint32_t sc = b[74 + i];
        r.l0 = static_cast<int32_t>((sc & 15u) * 2u + 1u);
        r.l1 = static_cast<int32_t>((sc >> 4) * 2u + 1u);
        const uint32_t qh = b[66 + i];
        const uint32_t qs = rd<uint32_t>(b + 2 + 4 * i);
        const uint32_t sg = rd<uint32_t>(b + 34 + 4 * i);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = lut[((qs >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u)];
            sign_pair_s8((sg >> (8 * l)) & 0xFFu, static_cast<uint32_t>(g),
                         static_cast<uint32_t>(g >> 32), r.w[2 * l], r.w[2 * l + 1]);
        }
    } else if constexpr (QT == kIQ2_XS) {
        r.d = rd_f16(b);
        const uint32_t sc = b[66 + i];
        r.l0 = static_cast<int32_t>((sc & 15u) * 2u + 1u);
        r.l1 = static_cast<int32_t>((sc >> 4) * 2u + 1u);
        const uint2 qs = rd<uint2>(b + 2 + 8 * i);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = ((l < 2 ? qs.x : qs.y) >> (16 * (l & 1))) & 0xFFFFu;
            const uint64_t g = lut[q & 511u];
            iq_sign_pair_from_s7(q >> 9, static_cast<uint32_t>(g),
                                 static_cast<uint32_t>(g >> 32), r.w[2 * l], r.w[2 * l + 1]);
        }
    } else if constexpr (QT == kIQ2_XXS) {
        r.d = rd_f16(b);
        const uint2 aux = rd<uint2>(b + 2 + 8 * i);
        r.l0 = static_cast<int32_t>((aux.y >> 28) * 2u + 1u);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = lut[(aux.x >> (8 * l)) & 0xFFu];
            iq_sign_pair_from_s7((aux.y >> (7 * l)) & 127u, static_cast<uint32_t>(g),
                                 static_cast<uint32_t>(g >> 32), r.w[2 * l], r.w[2 * l + 1]);
        }
    } else if constexpr (QT == kIQ1_S) {
        const uint16_t* u16 = reinterpret_cast<const uint16_t*>(lut);
        r.d = rd_f16(b);
        const uint32_t qh = rd<uint16_t>(b + 34 + 2 * i);
        const uint32_t qs = rd<uint32_t>(b + 2 + 4 * i);
        r.l0 = static_cast<int32_t>(((qh >> 12) & 7u) * 2u + 1u);
        const bool neg = (qh & 0x8000u) != 0u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = u16[((qs >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8)];
            r.w[2 * l] = static_cast<int32_t>(iq1_bytes(spread2(c & 0xFFu), neg));
            r.w[2 * l + 1] = static_cast<int32_t>(iq1_bytes(spread2(c >> 8), neg));
        }
    } else if constexpr (QT == kIQ1_M) {
        const uint16_t* u16 = reinterpret_cast<const uint16_t*>(lut);
        const uint2 sc = rd<uint2>(b + 48);
        const uint16_t s16 = static_cast<uint16_t>(
            ((sc.x >> 12) & 0x000Fu) | ((sc.x >> 24) & 0x00F0u) |
            ((sc.y >> 4) & 0x0F00u) | ((sc.y >> 16) & 0xF000u));
        __half dh;
        __builtin_memcpy(&dh, &s16, 2);
        r.d = __half2float(dh);
        const uint32_t scv = ((i < 4 ? sc.x : sc.y) >> (16 * ((i >> 1) & 1))) >> (6 * (i & 1));
        r.l0 = static_cast<int32_t>((scv & 7u) * 2u + 1u);
        r.l1 = static_cast<int32_t>(((scv >> 3) & 7u) * 2u + 1u);
        const uint32_t qs = rd<uint32_t>(b + 4 * i);
        const uint32_t qh = rd<uint16_t>(b + 32 + 2 * i);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t h = qh >> (4 * l);
            const uint32_t c = u16[((qs >> (8 * l)) & 0xFFu) | ((h & 7u) << 8)];
            const bool neg = (h & 8u) != 0u;
            r.w[2 * l] = static_cast<int32_t>(iq1_bytes(spread2(c & 0xFFu), neg));
            r.w[2 * l + 1] = static_cast<int32_t>(iq1_bytes(spread2(c >> 8), neg));
        }
    } else if constexpr (QT == kRP2_IQ1) {
        // Repacked IQ1: codes 0..2 are g + 1, one f16 scale per 16 weights,
        // one delta sign per 8 weights.
        const uint2 qs = rd<uint2>(b + 8 * i);
        const uint32_t sc = rd<uint32_t>(b + 64 + 4 * i);
        const uint32_t neg = rd<uint32_t>(b + 96) >> (4 * i);
        __half h0, h1;
        const uint16_t s0 = static_cast<uint16_t>(sc), s1 = static_cast<uint16_t>(sc >> 16);
        __builtin_memcpy(&h0, &s0, 2);
        __builtin_memcpy(&h1, &s1, 2);
        r.d = __half2float(h0);
        r.d1 = __half2float(h1);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (l < 2 ? qs.x : qs.y) >> (16 * (l & 1));
            const uint32_t s = ((neg >> l) & 1u) ? 0x04040404u : 0u;
            // code 0,1,2 -> 8 * (code - 1) +- 1
            r.w[2 * l] = static_cast<int32_t>(perm(0x0007FFF7u, 0x000901F9u, spread2(c & 0xFFu) | s));
            r.w[2 * l + 1] = static_cast<int32_t>(perm(0x0007FFF7u, 0x000901F9u, spread2((c >> 8) & 0xFFu) | s));
        }
    } else if constexpr (QT == kIQ4_XS) {
        r.d = rd_f16(b);
        const uint32_t sh = rd<uint16_t>(b + 2);
        const uint32_t lo = (static_cast<uint32_t>(b[4 + (i >> 1)]) >> (4 * (i & 1))) & 15u;
        r.l0 = static_cast<int32_t>(lo | (((sh >> (2 * i)) & 3u) << 4)) - 32;
        const uint4 q = rd<uint4>(b + 8 + 16 * i);
        // Two 8-entry byte lookups selected by bit 3 of each nibble.
        const uint32_t p[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t v = j < 4 ? p[j] : p[j - 4] >> 4;
            const uint32_t idx = v & 0x07070707u;
            const uint32_t neg = perm(0xF6EADDCFu, 0xBFAD9881u, idx);  // -127..-10
            const uint32_t pos = perm(0x71594535u, 0x26190D01u, idx);  // 1..113
            const uint32_t m = iq_sign_xor_mask((v >> 3) & 0x01010101u);
            r.w[j] = static_cast<int32_t>((pos & m) | (neg & ~m));
        }
    } else if constexpr (QT == kQ4_K) {
        const uint32_t dm = rd<uint32_t>(b);
        const uint16_t db = static_cast<uint16_t>(dm), mb = static_cast<uint16_t>(dm >> 16);
        __half dh, mh;
        __builtin_memcpy(&dh, &db, 2);
        __builtin_memcpy(&mh, &mb, 2);
        r.d = __half2float(dh);
        r.d1 = -__half2float(mh);
        const uint8_t* s = b + 4;
        if (i < 4) {
            r.l0 = s[i] & 63;
            r.m0 = s[i + 4] & 63;
        } else {
            r.l0 = (s[i + 4] & 0x0F) | ((s[i - 4] >> 6) << 4);
            r.m0 = (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
        }
        const uint8_t* q = b + 16 + 32 * (i >> 1);
        const uint4 qa = rd<uint4>(q), qb = rd<uint4>(q + 16);
        const uint32_t p[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const int hi = 4 * (i & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) r.w[j] = static_cast<int32_t>((p[j] >> hi) & 0x0F0F0F0Fu);
    } else if constexpr (QT == kQ2_K) {
        const int n128 = i >> 2, j = i & 3;
        const uint32_t dm = rd<uint32_t>(b + 80);
        const uint16_t db = static_cast<uint16_t>(dm), mb = static_cast<uint16_t>(dm >> 16);
        __half dh, mh;
        __builtin_memcpy(&dh, &db, 2);
        __builtin_memcpy(&mh, &mb, 2);
        r.d = __half2float(dh);
        r.d1 = -__half2float(mh);
        const uint32_t sc = rd<uint16_t>(b + 8 * n128 + 2 * j);
        r.l0 = static_cast<int32_t>(sc & 15u);
        r.m0 = static_cast<int32_t>((sc >> 4) & 15u);
        r.l1 = static_cast<int32_t>((sc >> 8) & 15u);
        r.m1 = static_cast<int32_t>((sc >> 12) & 15u);
        const uint8_t* q = b + 16 + 32 * n128;
        const uint4 qa = rd<uint4>(q), qb = rd<uint4>(q + 16);
        const uint32_t p[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) r.w[t] = static_cast<int32_t>((p[t] >> (2 * j)) & 0x03030303u);
    } else if constexpr (QT == kQ3_K) {
        const int n128 = i >> 2, j = i & 3;
        r.d = rd_f16(b + 108);
        // Scale 2 * i + h: low 4 bits in bytes 96..103, high 2 bits in 104..107.
        const uint32_t lo = rd<uint16_t>(b + 96 + 2 * j) >> (4 * n128);
        const uint32_t hi = rd<uint32_t>(b + 104);
        const int is = 2 * i;
        const uint32_t h0 = hi >> (8 * (is & 3) + 2 * (is >> 2));
        const uint32_t h1 = hi >> (8 * ((is + 1) & 3) + 2 * ((is + 1) >> 2));
        r.l0 = static_cast<int32_t>((lo & 15u) | ((h0 & 3u) << 4)) - 32;
        r.l1 = static_cast<int32_t>(((lo >> 8) & 15u) | ((h1 & 3u) << 4)) - 32;
        const uint8_t* q = b + 32 + 32 * n128;
        const uint4 qa = rd<uint4>(q), qb = rd<uint4>(q + 16);
        const uint4 ha = rd<uint4>(b), hb = rd<uint4>(b + 16);
        const uint32_t p[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const uint32_t h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t c = ((p[t] >> (2 * j)) & 0x03030303u)
                | (((h[t] >> i) & 0x01010101u) << 2);
            // code 0..7 -> code - 4, so the activation sum is not needed.
            r.w[t] = static_cast<int32_t>(perm(0x03020100u, 0xFFFEFDFCu, c));
        }
    } else if constexpr (QT == kQ8_0) {
        r.d = rd_f16(b);
        const uint4 qa = rd<uint4>(b + 2), qb = rd<uint4>(b + 18);
        const uint32_t p[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) r.w[t] = static_cast<int32_t>(p[t]);
    } else if constexpr (QT == kQ2_0) {
        r.d = rd_f16(b);
        const uint2 q = rd<uint2>(b + 2 + 8 * i);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            r.w[t] = static_cast<int32_t>(u32[((t < 4 ? q.x : q.y) >> (8 * (t & 3))) & 0xFFu]);
        }
    }
    return r;
}

// Integer part of one sub-block: sum(w * x), with the two integer scales
// already applied where a format has them.
template <int QT>
__device__ __forceinline__ int32_t dot32(const Weights32& r, const int32_t* x) {
    int32_t a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) a = sdot4(r.w[j], x[j], a);
    if constexpr (two_scales(QT)) {
#pragma unroll
        for (int j = 4; j < 8; ++j) b = sdot4(r.w[j], x[j], b);
        return mul24s(a, r.l0) + mul24s(b, r.l1);
    } else {
#pragma unroll
        for (int j = 4; j < 8; ++j) a = sdot4(r.w[j], x[j], a);
        return a;
    }
}

constexpr uint32_t dpp8_xor(int k) {
    uint32_t s = 0;
    for (uint32_t l = 0; l < 8; ++l) s |= ((l ^ static_cast<uint32_t>(k)) & 7u) << (3 * l);
    return s;
}

// Lane l of each group of 8 gets the value of lane (SEL >> 3l) & 7, as one VALU
// move.  Inline assembly instead of the intrinsic alone: after instruction
// selection LLVM may sink the intrinsic's move into a branch that only some
// lanes take ("if (lane == 0) store(sum)"), where it reads lanes that are
// switched off.  Inline assembly in device code is convergent and stays put.
#if defined(__gfx1200__) || defined(__gfx1201__)
template <uint32_t SEL>
__device__ __forceinline__ uint32_t move_dpp8(uint32_t v) {
#if defined(SB32_GFX12_ASM)
    uint32_t r;
    asm volatile("v_mov_b32_dpp %0, %1 dpp8:[%c2,%c3,%c4,%c5,%c6,%c7,%c8,%c9]"
        : "=v"(r)
        : "v"(v), "n"(SEL & 7u), "n"((SEL >> 3) & 7u), "n"((SEL >> 6) & 7u),
          "n"((SEL >> 9) & 7u), "n"((SEL >> 12) & 7u), "n"((SEL >> 15) & 7u),
          "n"((SEL >> 18) & 7u), "n"((SEL >> 21) & 7u));
    return r;
#else
    return __builtin_amdgcn_mov_dpp8(v, SEL); // tools/hip_emu
#endif
}
#endif

// Value of lane ^ K (K < 8) as one VALU move; __shfl_xor goes through LDS.
template <int K>
__device__ __forceinline__ uint32_t swap8(uint32_t v) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return move_dpp8<dpp8_xor(K)>(v);
#else
    return __shfl_xor(v, K);
#endif
}

template <int K>
__device__ __forceinline__ float swap8f(float v) {
    return __uint_as_float(swap8<K>(__float_as_uint(v)));
}

// v[lane] + v[lane ^ K] as one instruction.  From the intrinsics the compiler
// makes three (copy, DPP move, add), and the reductions run once per row,
// token and step.
#if defined(SB32_GFX12_ASM)
#define SB32_ADD_XOR(NAME, OP, T, SEL)                                         \
    __device__ __forceinline__ T NAME(T v) {                                   \
        T r;                                                                   \
        asm(OP " %0, %1, %1 dpp8:" SEL : "=&v"(r) : "v"(v));                   \
        return r;                                                              \
    }
SB32_ADD_XOR(add_xor4i, "v_add_nc_u32_dpp", int32_t, "[4,5,6,7,0,1,2,3]")
SB32_ADD_XOR(add_xor2i, "v_add_nc_u32_dpp", int32_t, "[2,3,0,1,6,7,4,5]")
SB32_ADD_XOR(add_xor1i, "v_add_nc_u32_dpp", int32_t, "[1,0,3,2,5,4,7,6]")
SB32_ADD_XOR(add_xor4f, "v_add_f32_dpp", float, "[4,5,6,7,0,1,2,3]")
SB32_ADD_XOR(add_xor2f, "v_add_f32_dpp", float, "[2,3,0,1,6,7,4,5]")
SB32_ADD_XOR(add_xor1f, "v_add_f32_dpp", float, "[1,0,3,2,5,4,7,6]")
#undef SB32_ADD_XOR
#else
__device__ __forceinline__ int32_t add_xor4i(int32_t v) { return v + __shfl_xor(v, 4); }
__device__ __forceinline__ int32_t add_xor2i(int32_t v) { return v + __shfl_xor(v, 2); }
__device__ __forceinline__ int32_t add_xor1i(int32_t v) { return v + __shfl_xor(v, 1); }
__device__ __forceinline__ float add_xor4f(float v) { return v + __shfl_xor(v, 4); }
__device__ __forceinline__ float add_xor2f(float v) { return v + __shfl_xor(v, 2); }
__device__ __forceinline__ float add_xor1f(float v) { return v + __shfl_xor(v, 1); }
#endif

// Sum over each group of 8 lanes; every lane of the group gets the sum.
__device__ __forceinline__ int32_t sum8(int32_t v) {
    return add_xor1i(add_xor2i(add_xor4i(v)));
}

__device__ __forceinline__ float lane_value(float v, int lane) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(v), lane));
#else
    return __shfl(v, lane);
#endif
}

__device__ __forceinline__ uint32_t first_lane(uint32_t v) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_readlane(v, 0);
#else
    return __shfl(v, 0);
#endif
}

// Sum over the wave in one fixed order: 4, 2, 1 inside groups of 8 lanes, then
// ((g0 + g1) + (g2 + g3)).
__device__ __forceinline__ float sum32(float v) {
    v = add_xor1f(add_xor2f(add_xor4f(v)));
    return (lane_value(v, 0) + lane_value(v, 8)) + (lane_value(v, 16) + lane_value(v, 24));
}

// Q8_1 activation block: d, d * sum(q), 32 signed bytes.
struct Q81 {
    float   d;
    float   s;
    int32_t q[8];
};
static_assert(sizeof(Q81) == 40, "Q8_1 block must stay 40 bytes");

__device__ __forceinline__ Q81 load_x(const Q81* p) {
    // 128 + 128 + 64 bit reads.
    const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
    uint4 a, b;
    uint2 c;
    __builtin_memcpy(&a, u, 16);
    __builtin_memcpy(&b, u + 4, 16);
    __builtin_memcpy(&c, u + 8, 8);
    Q81 r;
    r.d = __uint_as_float(a.x);
    r.s = __uint_as_float(a.y);
    r.q[0] = static_cast<int32_t>(a.z); r.q[1] = static_cast<int32_t>(a.w);
    r.q[2] = static_cast<int32_t>(b.x); r.q[3] = static_cast<int32_t>(b.y);
    r.q[4] = static_cast<int32_t>(b.z); r.q[5] = static_cast<int32_t>(b.w);
    r.q[6] = static_cast<int32_t>(c.x); r.q[7] = static_cast<int32_t>(c.y);
    return r;
}

// acc + (sub-block of W) . (sub-block of X), one int -> float conversion.
template <int QT>
__device__ __forceinline__ float accumulate(const Weights32& r, const Q81& x, float acc) {
    if constexpr (QT == kRP2_IQ1) {
        int32_t a = 0, b = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a = sdot4(r.w[j], x.q[j], a);
            b = sdot4(r.w[j + 4], x.q[j + 4], b);
        }
        const float v = fmaf(r.d, static_cast<float>(a), r.d1 * static_cast<float>(b));
        return fmaf(v, 0.125f * x.d, acc);
    } else if constexpr (QT == kQ2_K) {
        int32_t s0 = 0, s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = sdot4(0x01010101, x.q[j], s0);
            s1 = sdot4(0x01010101, x.q[j + 4], s1);
        }
        const float w = static_cast<float>(dot32<QT>(r, x.q));
        const float m = static_cast<float>(mul24s(s0, r.m0) + mul24s(s1, r.m1));
        return fmaf(fmaf(r.d, w, r.d1 * m), x.d, acc);
    } else {
        const float unit = two_scales(QT)
            ? r.d * scale_unit(QT)
            : r.d * (scale_unit(QT) * static_cast<float>(r.l0));
        acc = fmaf(unit * x.d, static_cast<float>(dot32<QT>(r, x.q)), acc);
        if constexpr (QT == kQ4_K) {
            acc = fmaf(r.d1 * static_cast<float>(r.m0), x.s, acc);
        }
        return acc;
    }
}

} // namespace sb32
