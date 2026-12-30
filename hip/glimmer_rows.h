// One row of a quantized matrix times one Q8_1 vector, for single-token decode.
//
// The loads of a step (and of U unrolled steps) come before the first use, so a
// wave has several cache lines on their way at once.  The float operations and
// their order per lane are part of the result: changing which weights a lane
// adds up changes the last bits of the answer.
#pragma once

#include "prefetch.h"

#include "quant_sb32.h"

#include <type_traits>

namespace glimmer {

using sb32::perm;
using sb32::rd;
using sb32::rd_f16;
using sb32::sdot4;

struct X { float d, s; int32_t q[8]; }; // 32 activations in Q8_1

// How the 32 lanes of a wave share a row.
enum Layout {
    kSub32, // lane = 32 weights, a step is four superblocks
    kSub8,  // lane = 8 weights, a step is one superblock
    kQ80,   // lane = 4 weights, a step is four 32-weight blocks
    kQ20,   // lane = 4 weights, a step is two 64-weight blocks
};

// Q4_K and IQ4_XS exist in both superblock layouts.
constexpr int kLanes8 = 100;
constexpr int base_type(int qt) { return qt >= kLanes8 ? qt - kLanes8 : qt; }

constexpr Layout layout(int qt) {
    switch (qt) {
        case 8: return kQ80;
        case 42: return kQ20;
        case 12: case 16: case 17: case 18: case 21: case 22: case 23: return kSub32;
        default: return kSub8;
    }
}

struct Raw { uint32_t a, b, c, e, f[4]; float d; uint32_t sc, qh; };

template <int QT>
__device__ __forceinline__ Raw load(const uint8_t* b, int i, int lane) {
    Raw r;
    if constexpr (QT == 8) {
        r.d = rd_f16(b); r.a = rd<uint32_t>(b + 2 + 4 * i);
    } else if constexpr (QT == 42) {
        r.d = rd_f16(b); r.a = b[2 + i];
    } else if constexpr (base_type(QT) == 12) {
        // Bytes 4..15 hold the 6-bit scales and minimums of the eight sub-blocks.
        r.c = rd<uint32_t>(b);
        const uint8_t* s = b + 4;
        if (i < 4) {
            r.sc = s[i] & 63u; r.qh = s[i + 4] & 63u;
        } else {
            const uint32_t v = s[i + 4];
            r.sc = (v & 15u) | ((s[i - 4] >> 6) << 4); r.qh = (v >> 4) | ((s[i] >> 6) << 4);
        }
        const uint8_t* q = b + 16 + 32 * (i >> 1);
        if constexpr (QT == 12) {
            const uint4 p = rd<uint4>(q), o = rd<uint4>(q + 16);
            r.a = p.x; r.b = p.y; r.e = p.z; r.f[0] = p.w; r.f[1] = o.x; r.f[2] = o.y; r.f[3] = o.z; r.d = __int_as_float(static_cast<int>(o.w));
        } else {
            const uint2 p = rd<uint2>(q + 8 * (lane & 3)); r.a = p.x; r.b = p.y;
        }
    } else if constexpr (QT == 23 + kLanes8) {
        r.d = rd_f16(b); r.sc = b[4 + (i >> 1)]; r.qh = rd<uint16_t>(b + 2);
        const uint2 q = rd<uint2>(b + 8 + 16 * i + 8 * (lane & 1)); r.a = q.x; r.b = q.y;
    } else if constexpr (QT == 21) {
        r.d = rd_f16(b); r.sc = b[106 + (i >> 1)]; r.qh = b[66 + i];
        r.c = rd<uint32_t>(b + 74 + 4 * i);
        const uint2 q = rd<uint2>(b + 2 + 8 * i); r.a = q.x; r.b = q.y;
    } else if constexpr (QT == 18) {
        r.d = rd_f16(b); r.c = rd<uint32_t>(b + 66 + 4 * i);
        const uint2 q = rd<uint2>(b + 2 + 8 * i); r.a = q.x; r.b = q.y;
    } else if constexpr (QT == 22) {
        r.d = rd_f16(b); r.sc = b[74 + i]; r.qh = b[66 + i];
        r.a = rd<uint32_t>(b + 2 + 4 * i); r.c = rd<uint32_t>(b + 34 + 4 * i);
    } else if constexpr (QT == 17) {
        r.d = rd_f16(b); r.sc = b[66 + i];
        const uint2 q = rd<uint2>(b + 2 + 8 * i); r.a = q.x; r.b = q.y;
    } else if constexpr (QT == 16) {
        r.d = rd_f16(b);
        const uint2 q = rd<uint2>(b + 2 + 8 * i); r.a = q.x; r.b = q.y;
    } else if constexpr (QT == 23) {
        r.d = rd_f16(b); r.sc = b[4 + (i >> 1)]; r.qh = rd<uint16_t>(b + 2);
        const uint4 q = rd<uint4>(b + 8 + 16 * i); r.a = q.x; r.b = q.y; r.c = q.z; r.e = q.w;
    } else if constexpr (QT == 10) {
        const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
        r.sc = b[n128 * 8 + j * 2 + half16]; r.c = rd<uint32_t>(b + 80);
        const uint2 q = rd<uint2>(b + 16 + n128 * 32 + half16 * 16 + sub8 * 8); r.a = q.x; r.b = q.y;
    } else if constexpr (QT == 11) {
        const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
        const int is = n128 * 8 + j * 2 + half16;
        r.sc = b[96 + (is & 7)]; r.qh = b[104 + (is & 3)]; r.d = rd_f16(b + 108);
        const uint2 q = rd<uint2>(b + 32 + n128 * 32 + half16 * 16 + sub8 * 8); r.a = q.x; r.b = q.y;
        const uint2 h = rd<uint2>(b + half16 * 16 + sub8 * 8); r.c = h.x; r.e = h.y;
    } else if constexpr (QT == 50) {
        r.a = rd<uint16_t>(b + lane * 2); r.d = rd_f16(b + 64 + (lane >> 1) * 2);
        r.c = b[96 + (lane >> 3)];
    }
    return r;
}

// The activations of one lane and step.
constexpr int x_words(int qt) { return layout(qt) == kSub32 ? 8 : layout(qt) == kSub8 ? 2 : 1; }
template <int QT> struct XV { int32_t q[x_words(QT)]; float d, s; };
template <int QT>
__device__ __forceinline__ XV<QT> load_x(const X* x, int lane) {
    XV<QT> r;
    if constexpr (layout(QT) == kSub32) {
        const uint4 p = rd<uint4>(reinterpret_cast<const uint8_t*>(x->q));
        const uint4 q = rd<uint4>(reinterpret_cast<const uint8_t*>(x->q + 4));
        r.q[0] = p.x; r.q[1] = p.y; r.q[2] = p.z; r.q[3] = p.w; r.q[4] = q.x; r.q[5] = q.y; r.q[6] = q.z; r.q[7] = q.w;
    } else if constexpr (layout(QT) == kSub8) {
        const uint2 p = rd<uint2>(reinterpret_cast<const uint8_t*>(x->q + 2 * (lane & 3)));
        r.q[0] = p.x; r.q[1] = p.y;
    } else {
        r.q[0] = x->q[lane & 7];
    }
    r.d = x->d;
    if constexpr (base_type(QT) == 12) r.s = x->s;
    return r;
}

// The eight values of IQ4_XS that a nibble picks from.
__device__ __forceinline__ int32_t iq4_values(uint32_t v) {
    const uint32_t idx = v & 0x07070707u;
    const uint32_t neg = perm(0xF6EADDCFu, 0xBFAD9881u, idx), pos = perm(0x71594535u, 0x26190D01u, idx);
    const uint32_t m = iq_sign_xor_mask((v >> 3) & 0x01010101u);
    return static_cast<int32_t>((pos & m) | (neg & ~m));
}

template <int QT>
__device__ __forceinline__ float use(const Raw& r, const XV<QT>& x, int i, int lane, const uint64_t* lut, float acc) {
    const uint32_t* u32 = reinterpret_cast<const uint32_t*>(lut);
    int32_t w0, w1;
    if constexpr (QT == 8) {
        return fmaf(r.d * x.d, static_cast<float>(sdot4(static_cast<int32_t>(r.a), x.q[0], 0)), acc);
    } else if constexpr (QT == 42) {
        return fmaf(r.d * x.d, static_cast<float>(sdot4(static_cast<int32_t>(u32[r.a]), x.q[0], 0)), acc);
    } else if constexpr (base_type(QT) == 12) {
        const uint16_t h0 = static_cast<uint16_t>(r.c), h1 = static_cast<uint16_t>(r.c >> 16);
        __half dh, mh; __builtin_memcpy(&dh, &h0, 2); __builtin_memcpy(&mh, &h1, 2);
        const float ds = __half2float(dh) * static_cast<float>(r.sc) * x.d, ms = -__half2float(mh) * static_cast<float>(r.qh);
        if constexpr (QT == 12) {
            const uint32_t p[8] = {r.a, r.b, r.e, r.f[0], r.f[1], r.f[2], r.f[3], static_cast<uint32_t>(__float_as_int(r.d))};
            int32_t dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = sdot4(static_cast<int32_t>((p[j] >> (4 * (i & 1))) & 0x0F0F0F0Fu), x.q[j], dot);
            return acc + fmaf(ds, static_cast<float>(dot), ms * x.s);
        } else {
            const int hi = 4 * (i & 1);
            w0 = static_cast<int32_t>((r.a >> hi) & 0x0F0F0F0Fu); w1 = static_cast<int32_t>((r.b >> hi) & 0x0F0F0F0Fu);
            acc = fmaf(ds, static_cast<float>(sdot4(w1, x.q[1], sdot4(w0, x.q[0], 0))), acc);
            return (lane & 3) == 0 ? fmaf(ms, x.s, acc) : acc;
        }
    } else if constexpr (QT == 23 + kLanes8) {
        const int ls = static_cast<int>(((r.sc >> (4 * (i & 1))) & 15u) | (((r.qh >> (2 * i)) & 3u) << 4));
        const float dl = r.d * static_cast<float>(ls - 32);
        const int hi = (lane & 2) ? 4 : 0;
        const int32_t dot = sdot4(iq4_values(r.b >> hi), x.q[1], sdot4(iq4_values(r.a >> hi), x.q[0], 0));
        return fmaf(dl * x.d, static_cast<float>(dot), acc);
    } else if constexpr (QT == 21 || QT == 18) {
        float db;
        if constexpr (QT == 21) db = r.d * static_cast<float>(static_cast<int>(1 + 2 * ((r.sc >> (4 * (i & 1))) & 15u)));
        else db = r.d * (0.5f + static_cast<float>(r.c >> 28)) * 0.5f;
        int32_t dot = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = (l < 2 ? r.a : r.b) >> (16 * (l & 1));
            if constexpr (QT == 21) {
                sb32::sign_pair_s8((r.c >> (8 * l)) & 0xFFu, u32[(q & 0xFFu) | ((r.qh << (8 - 2 * l)) & 256u)],
                                   u32[((q >> 8) & 0xFFu) | ((r.qh << (7 - 2 * l)) & 256u)], w0, w1);
            } else {
                iq_sign_pair_from_s7((r.c >> (7 * l)) & 127u, u32[q & 0xFFu], u32[(q >> 8) & 0xFFu], w0, w1);
            }
            dot = sdot4(w1, x.q[2 * l + 1], sdot4(w0, x.q[2 * l], dot));
        }
        return fmaf(db * x.d, static_cast<float>(dot), acc);
    } else if constexpr (QT == 22 || QT == 17) {
        int32_t dot[2] = {0, 0};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            if constexpr (QT == 22) {
                const uint64_t g = lut[((r.a >> (8 * l)) & 0xFFu) | ((r.qh << (8 - 2 * l)) & 0x300u)];
                sb32::sign_pair_s8((r.c >> (8 * l)) & 0xFFu, static_cast<uint32_t>(g), static_cast<uint32_t>(g >> 32), w0, w1);
            } else {
                const uint32_t q = ((l < 2 ? r.a : r.b) >> (16 * (l & 1))) & 0xFFFFu;
                const uint64_t g = lut[q & 511u];
                iq_sign_pair_from_s7(q >> 9, static_cast<uint32_t>(g), static_cast<uint32_t>(g >> 32), w0, w1);
            }
            dot[l >> 1] = sdot4(w1, x.q[2 * l + 1], sdot4(w0, x.q[2 * l], dot[l >> 1]));
        }
        const float s_lo = 0.5f + static_cast<float>(r.sc & 15), s_hi = 0.5f + static_cast<float>(r.sc >> 4);
        return fmaf(r.d * 0.25f * x.d, fmaf(s_lo, static_cast<float>(dot[0]), s_hi * static_cast<float>(dot[1])), acc);
    } else if constexpr (QT == 16) {
        const float db = r.d * (0.5f + static_cast<float>(r.b >> 28)) * 0.25f;
        int32_t dot = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = lut[(r.a >> (8 * l)) & 0xFFu];
            iq_sign_pair_from_s7((r.b >> (7 * l)) & 127u, static_cast<uint32_t>(g), static_cast<uint32_t>(g >> 32), w0, w1);
            dot = sdot4(w1, x.q[2 * l + 1], sdot4(w0, x.q[2 * l], dot));
        }
        return fmaf(db * x.d, static_cast<float>(dot), acc);
    } else if constexpr (QT == 23) {
        const int ls = static_cast<int>(((r.sc >> (4 * (i & 1))) & 15u) | (((r.qh >> (2 * i)) & 3u) << 4));
        const float dl = r.d * static_cast<float>(ls - 32);
        const uint32_t p[4] = {r.a, r.b, r.c, r.e};
        int32_t dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = sdot4(iq4_values(j < 4 ? p[j] : p[j - 4] >> 4), x.q[j], dot);
        }
        return fmaf(dl * x.d, static_cast<float>(dot), acc);
    } else {
        const int32_t sx = sdot4(0x01010101, x.q[1], sdot4(0x01010101, x.q[0], 0));
        if constexpr (QT == 10) {
            const int shift = 2 * ((lane >> 2) & 3);
            const uint16_t h0 = static_cast<uint16_t>(r.c), h1 = static_cast<uint16_t>(r.c >> 16);
            __half d, m; __builtin_memcpy(&d, &h0, 2); __builtin_memcpy(&m, &h1, 2);
            const float dl = __half2float(d) * static_cast<float>(r.sc & 15u), ml = __half2float(m) * static_cast<float>(r.sc >> 4);
            const int32_t dot = sdot4((r.b >> shift) & 0x03030303u, x.q[1], sdot4((r.a >> shift) & 0x03030303u, x.q[0], 0));
            return fmaf(x.d, fmaf(dl, static_cast<float>(dot), -ml * static_cast<float>(sx)), acc);
        } else if constexpr (QT == 11) {
            const int j = (lane >> 2) & 3, n128 = lane >> 4, is = n128 * 8 + j * 2 + ((lane >> 1) & 1);
            const int shift = 2 * j, hs = n128 * 4 + j;
            const uint32_t lo = (r.sc >> (is < 8 ? 0 : 4)) & 15u, hi = (r.qh >> (2 * (is >> 2))) & 3u;
            const float dl = r.d * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
            w0 = ((r.a >> shift) & 0x03030303u) | (((r.c >> hs) & 0x01010101u) << 2);
            w1 = ((r.b >> shift) & 0x03030303u) | (((r.e >> hs) & 0x01010101u) << 2);
            const int32_t dot = sdot4(w1, x.q[1], sdot4(w0, x.q[0], 0)) - (sx << 2);
            return fmaf(dl * x.d, static_cast<float>(dot), acc);
        } else { // 50
            w0 = sb32::spread2(r.a & 0xFFu); w1 = sb32::spread2(r.a >> 8);
            const int32_t dot = sdot4(w1, x.q[1], sdot4(w0, x.q[0], 0));
            const float dm = ((r.c >> (lane & 7)) & 1u) ? (-SWIK_IQ1S_DELTA - 1.0f) : (SWIK_IQ1S_DELTA - 1.0f);
            return fmaf(r.d * x.d, fmaf(dm, static_cast<float>(sx), static_cast<float>(dot)), acc);
        }
    }
}

// Same order as wave32_reduce_sum_q.
__device__ __forceinline__ float sum(float v) {
    v += __shfl_down(v, 16); v += __shfl_down(v, 8); v += __shfl_down(v, 4); v += __shfl_down(v, 2); v += __shfl_down(v, 1);
    return v;
}

// Row `row` of w times x; U steps are loaded before the first of them is used.
template <int QT, int U>
__device__ __forceinline__ float row(const X* x, const uint8_t* w, int row, int k, const uint64_t* lut) {
    swik_prefetch::code<20>();
    constexpr Layout L = layout(QT);
    constexpr int kElems = L == kQ80 ? 32 : L == kQ20 ? 64 : 256;
    constexpr int kStep = L == kSub8 ? 1 : L == kQ20 ? 2 : 4; // blocks per step
    constexpr int kBytes = sb32::block_bytes(base_type(QT));
    constexpr int kX = kStep * kElems / 32;
    const int lane = threadIdx.x & 31;
    const int first = L == kSub8 ? 0 : L == kQ20 ? lane >> 4 : lane >> 3;
    const int i = L == kSub8 ? lane >> 2 : L == kQ20 ? lane & 15 : lane & 7;
    const int blocks = k / kElems;
    const uint8_t* b = w + static_cast<size_t>(row) * blocks * kBytes + first * kBytes;
    const X* xp = x + first * (kElems / 32) + (L == kQ80 ? 0 : L == kQ20 ? i >> 3 : i);
    float acc = 0.0f;
    const auto steps = [&](auto count) __attribute__((always_inline)) {
        constexpr int C = decltype(count)::value;
        Raw raw[C];
        XV<QT> xv[C];
#pragma unroll
        for (int u = 0; u < C; ++u) raw[u] = load<QT>(b + u * kStep * kBytes, i, lane);
#pragma unroll
        for (int u = 0; u < C; ++u) xv[u] = load_x<QT>(xp + u * kX, lane);
#pragma unroll
        for (int u = 0; u < C; ++u) acc = use<QT>(raw[u], xv[u], i, lane, lut, acc);
        b += C * kStep * kBytes;
        xp += C * kX;
    };
    int ib = 0;
    for (; ib + U * kStep <= blocks; ib += U * kStep) steps(std::integral_constant<int, U>{});
    for (; ib < blocks; ib += kStep) {
        if (ib + first < blocks) steps(std::integral_constant<int, 1>{});
    }
    return sum(acc);
}

} // namespace glimmer
