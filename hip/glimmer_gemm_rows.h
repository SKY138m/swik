// Rows of a quantized matrix times 16 activation vectors at once, on the matrix
// units (WMMA).  A wave takes 16 rows; 256 columns of them are one block.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "quant_tables.h"

namespace glimmer16 {

typedef int8_t  i8x8_t __attribute__((ext_vector_type(8)));
typedef int32_t i32x8_t __attribute__((ext_vector_type(8)));
typedef float   fp32x8_t __attribute__((ext_vector_type(8)));

enum : int32_t {
    SQ_Q8_0 = 8, SQ_Q2_K = 10, SQ_Q3_K = 11, SQ_Q4_K = 12, SQ_IQ2_XXS = 16, SQ_IQ2_XS = 17, SQ_IQ3_XXS = 18,
    SQ_IQ3_S = 21, SQ_IQ2_S = 22, SQ_IQ4_XS = 23, SQ_Q2_0 = 42, SQ_RP2_IQ1 = 50,
    SQ_IQ4_HIGH = 51, // IQ4_XS without the low two bits of every code
};

// 256 columns of 16 activation vectors, laid out as the lanes of a wave read
// them: lane c + 16 * h works on vector c and on columns 8 * h .. 8 * h + 7 of
// each 16.
struct X16 {
    int8_t q[8][32][2][8]; // [pair of steps][lane][step]
    int8_t sum[2][32][8];  // sums of 16 columns in eighths of the scale, as hi * 128 + lo
    float  scale[16];
    float  pad[16];
};
constexpr float kSumSteps = 8.0f;

__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    return fmaxf(v, __shfl_xor(v, 1));
}

// A wave stores vector `t` of a block; lane l holds columns 8 * l .. 8 * l + 7.
__device__ __forceinline__ void store_x16(X16* x, int t, const float (&v)[8]) {
    const int lane = threadIdx.x & 31;
    float amax = 0.0f, s = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(v[e]));
    amax = wave_max(amax);
    s = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
    s += __shfl_xor(s, 1);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint2 pk;
    int8_t* p = reinterpret_cast<int8_t*>(&pk);
    #pragma unroll
    for (int e = 0; e < 8; ++e) p[e] = static_cast<int8_t>(__float2int_rn(v[e] * inv));
    const int u = lane >> 1, h = lane & 1;
    *reinterpret_cast<uint2*>(&x->q[u >> 1][t + 16 * h][u & 1][0]) = pk;
    if (h == 0) {
        const int q  = __float2int_rn(s * inv * kSumSteps);
        const int hi = min(127, max(-128, (q + 64) >> 7));
        x->sum[0][t + 16 * (u >> 3)][u & 7] = static_cast<int8_t>(hi);
        x->sum[1][t + 16 * (u >> 3)][u & 7] = static_cast<int8_t>(q - hi * 128);
    }
    if (lane == 0) x->scale[t] = amax * (1.0f / 127.0f);
}

__host__ __device__ constexpr bool il_supports(int qt) {
    return qt == SQ_Q8_0 || qt == SQ_Q2_0 || qt == SQ_Q2_K || qt == SQ_Q3_K ||
           qt == SQ_Q4_K || qt == SQ_IQ2_XS || qt == SQ_IQ2_S ||
           qt == SQ_IQ3_XXS || qt == SQ_IQ3_S || qt == SQ_IQ4_XS ||
           qt == SQ_IQ2_XXS || qt == SQ_RP2_IQ1 || qt == SQ_IQ4_HIGH;
}

// 16-byte chunks per lane in one 16-row x 256-column tile.
__host__ __device__ constexpr int il_nv(int qt) {
    switch (qt) {
        case SQ_Q8_0:    return 8;
        case SQ_Q2_0:    return 2;
        case SQ_Q2_K:    return 2;
        case SQ_Q3_K:    return 3;
        case SQ_Q4_K:    return 4;
        case SQ_IQ2_XS:  return 2;
        case SQ_IQ2_S:   return 2;
        case SQ_IQ3_XXS: return 2;
        case SQ_IQ3_S:   return 3;
        case SQ_IQ4_XS:  return 4;
        case SQ_IQ2_XXS: return 2;
        case SQ_RP2_IQ1: return 2;
        case SQ_IQ4_HIGH: return 2;
        default:         return 0;
    }
}

// Shared 16-bit words per row in one 256-column tile.
__host__ __device__ constexpr int il_side_words(int qt) {
    switch (qt) {
        case SQ_Q8_0:    return 8;
        case SQ_Q2_0:    return 4;
        case SQ_Q2_K:    return 10;
        case SQ_Q3_K:    return 7;
        case SQ_Q4_K:    return 8;
        case SQ_IQ2_XS:  return 5;
        case SQ_IQ2_S:   return 9;
        case SQ_IQ3_XXS: return 17;
        case SQ_IQ3_S:   return 7;
        case SQ_IQ4_XS:  return 4;
        case SQ_IQ2_XXS: return 1;
        case SQ_RP2_IQ1: return 18;
        case SQ_IQ4_HIGH: return 4;
        default:         return 0;
    }
}

// Bytes of one row over 256 columns.
__host__ __device__ constexpr int il_row_bytes(int qt) {
    switch (qt) {
        case SQ_Q8_0:    return 272;
        case SQ_Q2_0:    return 72;
        case SQ_Q2_K:    return 84;
        case SQ_Q3_K:    return 110;
        case SQ_Q4_K:    return 144;
        case SQ_IQ2_XS:  return 74;
        case SQ_IQ2_S:   return 82;
        case SQ_IQ3_XXS: return 98;
        case SQ_IQ3_S:   return 110;
        case SQ_IQ4_XS:  return 136;
        case SQ_IQ2_XXS: return 66;
        case SQ_RP2_IQ1: return 100;
        case SQ_IQ4_HIGH: return 72;
        default:         return 0;
    }
}

__device__ __forceinline__ i8x8_t pair_u32_to_i8x8(uint32_t u0, uint32_t u1) {
    uint2 pk = {u0, u1};
    i8x8_t out;
    __builtin_memcpy(&out, &pk, 8);
    return out;
}

template <bool kSignedW>
__device__ __forceinline__ i32x8_t wmma(i8x8_t x, i8x8_t w, i32x8_t acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, kSignedW, w, acc, false);
#else
    (void)x; (void)w;
    return acc;
#endif
}

__device__ __forceinline__ void add_float(fp32x8_t& acc, i32x8_t v, float scale) {
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = fmaf(static_cast<float>(v[e]), scale, acc[e]);
}

// Four weights are kept as four bytes of a register and changed together, and
// the step results are summed as integers: the scales inside a block are small
// integers times one float, so one multiply-add per result replaces a
// conversion and a float multiply-add.

// acc += v * scale, all within 24 bits.
__device__ __forceinline__ void add_scaled(i32x8_t& acc, i32x8_t v, int scale) {
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc[e] += ((v[e] << 8) >> 8) * ((scale << 8) >> 8);
    }
}

// Four 2-bit fields of the low byte to four bytes.
__device__ __forceinline__ uint32_t spread_2bit(uint32_t b) {
    b = (b | (b << 12)) & 0x000F000Fu;
    return (b | (b << 6)) & 0x03030303u;
}

// 0x01 or 0x00 in each byte to 0xFF or 0x00.
__device__ __forceinline__ uint32_t byte_mask(uint32_t bits) {
    return __builtin_amdgcn_perm(0u, 0u, bits | 0x0C0C0C0Cu);
}

// Four IQ4 codes in the low nibbles of `n` to their int8 values.
__device__ __forceinline__ uint32_t iq4_values(uint32_t n) {
    const uint32_t idx = n & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, idx);
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, idx);
    const uint32_t m = byte_mask((n >> 3) & 0x01010101u);
    return (hi & m) | (lo & ~m);
}

// Sign masks of eight weights: 0xFF in the bytes to negate. Blocks with 7 sign
// bits take the eighth from their parity.
template <bool kParity>
__device__ __forceinline__ uint64_t sign_entry(uint32_t i) {
    if (kParity) i = (i & 127u) | ((__popcll(i & 127u) & 1u) << 7);
    const uint32_t lo = byte_mask(((i & 15u) * 0x00204081u) & 0x01010101u);
    const uint32_t hi = byte_mask(((i >> 4) * 0x00204081u) & 0x01010101u);
    return lo | (static_cast<uint64_t>(hi) << 32);
}

__host__ __device__ constexpr bool il_has_signs(int qt) {
    return qt == SQ_IQ3_S || qt == SQ_IQ2_S || qt == SQ_IQ3_XXS || qt == SQ_IQ2_XS || qt == SQ_IQ2_XXS;
}
__host__ __device__ constexpr bool il_sign_parity(int qt) {
    return qt == SQ_IQ3_XXS || qt == SQ_IQ2_XS || qt == SQ_IQ2_XXS;
}

__device__ __forceinline__ i8x8_t signed_pair(uint32_t g0, uint32_t g1, uint64_t sign) {
    const uint32_t x0 = static_cast<uint32_t>(sign), x1 = static_cast<uint32_t>(sign >> 32);
    return pair_u32_to_i8x8((g0 ^ x0) + (x0 & 0x01010101u), (g1 ^ x1) + (x1 & 0x01010101u));
}

// The tables of a workgroup.
struct Luts {
    uint64_t sign[256];
    union { uint64_t u64[1024]; uint32_t u32[2048]; };
};

__device__ __forceinline__ void fill_luts(int qt, Luts& t) {
    const int id = threadIdx.x;
    if (il_sign_parity(qt)) {
        t.sign[id] = sign_entry<true>(id);
    } else if (il_has_signs(qt)) {
        t.sign[id] = sign_entry<false>(id);
    }
    if (qt == SQ_IQ3_XXS) t.u32[id] = iq3xxs_grid[id];
    if (qt == SQ_IQ3_S) for (int i = id; i < 512; i += 256) t.u32[i] = iq3s_grid[i];
    if (qt == SQ_IQ2_XXS) t.u64[id] = iq2xxs_grid[id];
    if (qt == SQ_IQ2_XS) for (int i = id; i < 512; i += 256) t.u64[i] = iq2xs_grid[i];
    if (qt == SQ_IQ2_S) for (int i = id; i < 1024; i += 256) t.u64[i] = iq2s_grid[i];
}

// What a lane needs of one block; loaded one block ahead of its use.
template <int QT>
struct Block {
    uint32_t L[il_nv(QT) * 4];
    uint32_t side[il_side_words(QT)];
    uint4    x[8];
    float4   scale[2];
    uint2    sum[2];
};

__host__ __device__ constexpr bool il_has_offsets(int qt) { return qt == SQ_Q2_K || qt == SQ_Q4_K; }

template <int QT>
__device__ __forceinline__ void load_block(Block<QT>& b, const uint8_t* w, const X16* x) {
    constexpr int NV = il_nv(QT);
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        const uint4 t = *reinterpret_cast<const uint4*>(w + v * 512 + lane * 16);
        b.L[v * 4 + 0] = t.x;
        b.L[v * 4 + 1] = t.y;
        b.L[v * 4 + 2] = t.z;
        b.L[v * 4 + 3] = t.w;
    }
    const uint16_t* side = reinterpret_cast<const uint16_t*>(w + NV * 512) + (lane & 15);
    #pragma unroll
    for (int j = 0; j < il_side_words(QT); ++j) b.side[j] = side[j * 16];
    #pragma unroll
    for (int v = 0; v < 8; ++v) b.x[v] = *reinterpret_cast<const uint4*>(&x->q[v][lane][0][0]);
    #pragma unroll
    for (int v = 0; v < 2; ++v) b.scale[v] = *reinterpret_cast<const float4*>(&x->scale[(lane >> 4) * 8 + v * 4]);
    if constexpr (il_has_offsets(QT)) {
        #pragma unroll
        for (int v = 0; v < 2; ++v) b.sum[v] = *reinterpret_cast<const uint2*>(&x->sum[v][lane][0]);
    }
}

// facc += one 256-column block of the lane's row, in units of the activation
// scale.  The offsets of Q2_K and Q4_K blocks multiply the activation sums, which
// is a matrix product of its own.
template <int QT>
__device__ __forceinline__ void eval_block(const Block<QT>& b, const Luts& lut, fp32x8_t& facc) {
    const int h = (threadIdx.x >> 4) & 1;
    const uint32_t (&L)[il_nv(QT) * 4] = b.L;
    auto W  = [&](int j) -> uint32_t { return (j & 1) ? (L[j >> 1] >> 16) : (L[j >> 1] & 0xFFFFu); };
    auto BY = [&](int j) -> uint32_t { return (L[j >> 2] >> (8 * (j & 3))) & 0xFFu; };
    auto S  = [&](int j) -> uint32_t { return b.side[j]; };
    auto SU = [&](int j) -> uint32_t { return S(j) | (S(j + 1) << 16); };
    auto SF = [&](int j) -> float {
        const uint16_t bits = static_cast<uint16_t>(b.side[j]);
        __half hh;
        __builtin_memcpy(&hh, &bits, 2);
        return __half2float(hh);
    };
    auto xs = [&](int u) -> i8x8_t {
        const uint4 v = b.x[u >> 1];
        return (u & 1) ? pair_u32_to_i8x8(v.z, v.w) : pair_u32_to_i8x8(v.x, v.y);
    };
    auto step_s = [&](int u, i8x8_t w8, i32x8_t acc) -> i32x8_t { return wmma<true>(xs(u), w8, acc); };
    auto step_u = [&](int u, i8x8_t w8, i32x8_t acc) -> i32x8_t { return wmma<false>(xs(u), w8, acc); };
    const i32x8_t izero = {0, 0, 0, 0, 0, 0, 0, 0};
    i32x8_t sum = izero;
    auto finish = [&](float d) { add_float(facc, sum, d); };
    auto subtract_offsets = [&](uint32_t m0, uint32_t m1, float mn) {
        const i8x8_t m = pair_u32_to_i8x8(m0, m1);
        const i32x8_t hi = wmma<false>(pair_u32_to_i8x8(b.sum[0].x, b.sum[0].y), m, izero);
        const i32x8_t lo = wmma<false>(pair_u32_to_i8x8(b.sum[1].x, b.sum[1].y), m, izero);
        i32x8_t t;
        #pragma unroll
        for (int e = 0; e < 8; ++e) t[e] = (hi[e] << 7) + lo[e];
        add_float(facc, t, mn * (-1.0f / kSumSteps));
    };

    if constexpr (QT == SQ_Q8_0) {
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            i32x8_t iacc = step_s(ib * 2, pair_u32_to_i8x8(L[ib * 4], L[ib * 4 + 1]), izero);
            iacc = step_s(ib * 2 + 1, pair_u32_to_i8x8(L[ib * 4 + 2], L[ib * 4 + 3]), iacc);
            add_float(facc, iacc, SF(ib));
        }
    } else if constexpr (QT == SQ_Q2_0) {
        #pragma unroll
        for (int ib = 0; ib < 4; ++ib) {
            i32x8_t iacc = izero;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int u = ib * 4 + q;
                const i8x8_t w8 = pair_u32_to_i8x8(
                    __builtin_amdgcn_perm(0u, 0x020100FFu, spread_2bit(BY(u * 2))),
                    __builtin_amdgcn_perm(0u, 0x020100FFu, spread_2bit(BY(u * 2 + 1))));
                iacc = step_s(u, w8, iacc);
            }
            add_float(facc, iacc, SF(ib));
        }
    } else if constexpr (QT == SQ_IQ3_S) {
        const uint32_t sc32 = SU(5);
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qh = (S(1 + (ib >> 1)) >> (8 * (ib & 1))) >> (2 * h);
            i32x8_t iacc = izero;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t qs2 = W(2 * ib + p);
                const uint32_t qhl = qh >> (4 * p);
                const uint32_t g1 = lut.u32[(qs2 & 0xFFu) | ((qhl << 8) & 256u)];
                const uint32_t g2 = lut.u32[(qs2 >> 8)    | ((qhl << 7) & 256u)];
                iacc = step_s(ib * 2 + p, signed_pair(g1, g2, lut.sign[BY(32 + 2 * ib + p)]), iacc);
            }
            add_scaled(sum, iacc, static_cast<int>(1u + 2u * ((sc32 >> (4 * ib)) & 15u)));
        }
        finish(SF(0));
    } else if constexpr (QT == SQ_IQ3_XXS) {
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux32 = SU(1 + 2 * ib);
            const uint32_t sg = aux32 >> (7 * h);
            i32x8_t iacc = izero;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t qs2 = W(2 * ib + p);
                iacc = step_s(ib * 2 + p,
                    signed_pair(lut.u32[qs2 & 0xFFu], lut.u32[qs2 >> 8], lut.sign[(sg >> (14 * p)) & 127u]), iacc);
            }
            add_scaled(sum, iacc, static_cast<int>(1u + 2u * (aux32 >> 28)));
        }
        finish(SF(0) * 0.25f);
    } else if constexpr (QT == SQ_IQ2_S) {
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qh = (S(1 + (ib >> 1)) >> (8 * (ib & 1))) >> (2 * h);
            const uint32_t sc = S(5 + (ib >> 1)) >> (8 * (ib & 1));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint64_t g = lut.u64[BY(4 * ib + p) | (((qh >> (4 * p)) & 3u) << 8)];
                const i8x8_t w8 = signed_pair(static_cast<uint32_t>(g), static_cast<uint32_t>(g >> 32), lut.sign[BY(4 * ib + 2 + p)]);
                add_scaled(sum, step_s(ib * 2 + p, w8, izero),
                           static_cast<int>(1u + 2u * ((sc >> (4 * p)) & 15u)));
            }
        }
        finish(SF(0) * 0.125f);
    } else if constexpr (QT == SQ_IQ2_XS) {
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t sc = S(1 + (ib >> 1)) >> (8 * (ib & 1));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t q = W(2 * ib + p);
                const uint64_t g = lut.u64[q & 511u];
                const i8x8_t w8 = signed_pair(static_cast<uint32_t>(g), static_cast<uint32_t>(g >> 32), lut.sign[q >> 9]);
                add_scaled(sum, step_s(ib * 2 + p, w8, izero),
                           static_cast<int>(1u + 2u * ((sc >> (4 * p)) & 15u)));
            }
        }
        finish(SF(0) * 0.125f);
    } else if constexpr (QT == SQ_Q2_K) {
        // 2-bit code times 4-bit scale fits a byte, so the scale goes into the weight.
        #pragma unroll
        for (int n128 = 0; n128 < 2; ++n128) {
            const uint32_t sc[2] = {SU(2 + n128 * 4), SU(4 + n128 * 4)};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t s4 = (sc[j >> 2] >> (8 * (j & 3))) & 15u;
                const uint32_t lut = (s4 * 0x020100u) | ((s4 * 3u) << 24);
                const int g = n128 * 4 + (j & 1) * 2;
                const int sh = j & 6;
                const i8x8_t w8 = pair_u32_to_i8x8(
                    __builtin_amdgcn_perm(0u, lut, (L[g] >> sh) & 0x03030303u),
                    __builtin_amdgcn_perm(0u, lut, (L[g + 1] >> sh) & 0x03030303u));
                sum = step_u(n128 * 8 + j, w8, sum);
            }
            if (n128 == 1) finish(SF(0));
        }
        const uint32_t m0 = h ? SU(6) : SU(2);
        const uint32_t m1 = h ? SU(8) : SU(4);
        subtract_offsets((m0 >> 4) & 0x0F0F0F0Fu, (m1 >> 4) & 0x0F0F0F0Fu, SF(1));
    } else if constexpr (QT == SQ_Q3_K) {
        const uint32_t s_lo[2] = {SU(1), SU(3)};
        const uint32_t s_hi  = SU(5);
        #pragma unroll
        for (int is = 0; is < 16; ++is) {
            const uint32_t lo4 = (s_lo[(is >> 2) & 1] >> (8 * (is & 3) + ((is >= 8) ? 4 : 0))) & 15u;
            const uint32_t hi2 = (s_hi >> (8 * (is & 3) + 2 * (is >> 2))) & 3u;
            const int n128 = is >> 3, j = (is & 7) >> 1, r = (is & 1) * 2;
            auto codes = [&](uint32_t q, uint32_t hb) -> uint32_t {
                const int from = n128 * 4 + j;
                const uint32_t b2 = ((from >= 2) ? (hb >> (from - 2)) : (hb << (2 - from))) & 0x04040404u;
                const uint32_t v = ((q >> (2 * j)) & 0x03030303u) | b2;
                return (v + 0x7C7C7C7Cu) ^ 0x80808080u;
            };
            const i8x8_t w8 = pair_u32_to_i8x8(
                codes(L[n128 * 4 + r], L[8 + r]), codes(L[n128 * 4 + r + 1], L[8 + r + 1]));
            add_scaled(sum, step_s(is, w8, izero),
                       static_cast<int>(lo4 | (hi2 << 4)) - 32);
        }
        finish(SF(0));
    } else if constexpr (QT == SQ_Q4_K) {
        const uint32_t sc0 = SU(2), sc1 = SU(4), sc2 = SU(6);
        const uint32_t sv[2] = {sc0 & 0x3F3F3F3Fu, (sc2 & 0x0F0F0F0Fu) | ((sc0 >> 2) & 0x30303030u)};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int g = (j >> 1) * 4;
            const int sh = (j & 1) * 4;
            i32x8_t iacc = step_u(j * 2,
                pair_u32_to_i8x8((L[g] >> sh) & 0x0F0F0F0Fu, (L[g + 1] >> sh) & 0x0F0F0F0Fu), izero);
            iacc = step_u(j * 2 + 1,
                pair_u32_to_i8x8((L[g + 2] >> sh) & 0x0F0F0F0Fu, (L[g + 3] >> sh) & 0x0F0F0F0Fu), iacc);
            add_scaled(sum, iacc, static_cast<int>((sv[j >> 2] >> (8 * (j & 3))) & 63u));
        }
        finish(SF(0));
        const uint32_t m4 = h ? (((sc2 >> 4) & 0x0F0F0F0Fu) | ((sc1 >> 2) & 0x30303030u)) : (sc1 & 0x3F3F3F3Fu);
        subtract_offsets(__builtin_amdgcn_perm(0u, m4, 0x01010000u), __builtin_amdgcn_perm(0u, m4, 0x03030202u), SF(1));
    } else if constexpr (QT == SQ_IQ4_XS) {
        const uint32_t sh = S(1);
        const uint32_t sl32 = SU(2);
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((sl32 >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const uint32_t a = L[ib * 2], b = L[ib * 2 + 1];
            i32x8_t iacc = step_s(ib * 2, pair_u32_to_i8x8(iq4_values(a), iq4_values(b)), izero);
            iacc = step_s(ib * 2 + 1, pair_u32_to_i8x8(iq4_values(a >> 4), iq4_values(b >> 4)), iacc);
            add_scaled(sum, iacc, ls);
        }
        finish(SF(0));
    } else if constexpr (QT == SQ_IQ4_HIGH) {
        // The mean value of the four codes that share their high bits.
        constexpr uint32_t kValues = 0x4712E4B1u;
        const uint32_t sh = S(1);
        const uint32_t sl32 = SU(2);
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((sl32 >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const uint32_t v = L[ib];
            i32x8_t iacc = izero;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                iacc = step_s(ib * 2 + p, pair_u32_to_i8x8(
                    __builtin_amdgcn_perm(0u, kValues, (v >> (4 * p)) & 0x03030303u),
                    __builtin_amdgcn_perm(0u, kValues, (v >> (4 * p + 2)) & 0x03030303u)), iacc);
            }
            add_scaled(sum, iacc, ls);
        }
        finish(SF(0));
    } else if constexpr (QT == SQ_IQ2_XXS) {
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t idx_rec = W(ib);
            const uint32_t meta = W(8 + ib);
            const uint32_t oth_meta = __shfl_xor_sync(0x00000000ffffffffull, meta, 16);
            const uint32_t db2 = meta >> 14, odb2 = (oth_meta >> 14) & 3u;
            const uint32_t db = (h == 0) ? (db2 | (odb2 << 2)) : (odb2 | (db2 << 2));
            i32x8_t iacc = izero;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint64_t g = lut.u64[(idx_rec >> (8 * p)) & 0xFFu];
                iacc = step_s(ib * 2 + p,
                    signed_pair(static_cast<uint32_t>(g), static_cast<uint32_t>(g >> 32), lut.sign[(meta >> (7 * p)) & 127u]), iacc);
            }
            add_scaled(sum, iacc, static_cast<int>(1u + 2u * db));
        }
        finish(SF(0) * 0.125f);
    } else if constexpr (QT == SQ_RP2_IQ1) {
        const uint32_t dbits = SU(16) >> h;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const uint32_t lut = ((dbits >> (u * 2)) & 1u) ? 0x0F07FFF7u : 0x110901F9u;
            const i8x8_t w8 = pair_u32_to_i8x8(
                __builtin_amdgcn_perm(0u, lut, spread_2bit(BY(u * 2))),
                __builtin_amdgcn_perm(0u, lut, spread_2bit(BY(u * 2 + 1))));
            add_float(facc, step_s(u, w8, izero), SF(u) * 0.125f);
        }
    }
}


} // namespace glimmer16
