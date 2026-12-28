// Quantized GEMM for small batches (1..16 tokens) on RDNA4, using WMMA with
// weights dequantized on the fly, plus the load-time weight repack it needs.
//
// Weight layout ("Tile16")
// ------------------------
// A wave computes 16 output rows at once: lanes c and c+16 both work on row
// (tile * 16 + c). Row-major block-quantized storage would send those 16 lanes
// to 16 unrelated addresses. The repack therefore interleaves every 16
// consecutive rows at 16-bit granularity:
//
//   row-major:  src16[(row * n_blk + jb) * n_u16 + w]
//   Tile16:     dst16[((tile * n_blk + jb) * n_u16 + w) * 16 + c]
//
//   tile = row / 16, c = row % 16
//   jb    : quantized block index along the row, 0 .. n_blk-1
//   w     : 16-bit word within the block, 0 .. n_u16-1
//   n_u16 : block size in bytes / 2
//
// The same word of 16 rows is then 32 contiguous bytes. A 16-bit unit is used
// because every supported block size is even, but not every one is a multiple
// of 4. Only the order of the words changes, so the size equals row-major.
// Rows must be a multiple of 16 and columns a multiple of the block length.
//
// Blocks holding 32 (Q8_0) or 64 (Q2_0) elements are consumed 8 or 4 at a time,
// so that all types advance in steps of 256 elements along K.

#include "kernels.h"
#include "quant_tables.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

// Workgroup barrier for data exchanged through LDS (__shared__) only.
// __syncthreads() also orders global memory: on RDNA4 in WGP mode that waits for
// in-flight global loads and runs `global_inv`, which empties the CU's L0 cache.
#define LDS_BARRIER()                                               \
    do {                                                            \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
        __builtin_amdgcn_s_barrier();                               \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
    } while (0)

namespace {

typedef _Float16 fp16x8_t __attribute__((ext_vector_type(8)));
typedef float    fp32x8_t __attribute__((ext_vector_type(8)));
// HIP's uint4 is a struct: clang 21/22 can leave a conditionally written uint4 in
// scratch or LDS instead of a register. A plain vector type stays in registers.
typedef uint32_t u32x4_t  __attribute__((ext_vector_type(4)));

enum SwikQuantType : int32_t {
    SQ_Q8_0    = 8,
    SQ_Q2_K    = 10,
    SQ_Q3_K    = 11,
    SQ_Q4_K    = 12,
    SQ_IQ2_XXS = 16,
    SQ_IQ2_XS  = 17,
    SQ_IQ3_XXS = 18,
    SQ_IQ1_S   = 19,
    SQ_IQ3_S   = 21,
    SQ_IQ2_S   = 22,
    SQ_IQ4_XS  = 23,
    SQ_IQ1_M   = 29,
    SQ_Q2_0    = 42,
    SQ_RP2_IQ1    = 50,
    SQ_RP4_IQ2S   = 53,
    SQ_RP4_IQ3S   = 54,
    SQ_RP4_IQ3XXS = 55,
};

__host__ __device__ __forceinline__ int sq_block_elems(int32_t t) {
    if (t == SQ_Q8_0) return 32;
    if (t == SQ_Q2_0) return 64;
    return 256;
}

__host__ __device__ __forceinline__ int sq_block_bytes(int32_t t) {
    switch (t) {
        case SQ_Q8_0:    return 34;
        case SQ_Q2_0:    return 18;
        case SQ_Q2_K:    return 84;
        case SQ_Q3_K:    return 110;
        case SQ_Q4_K:    return 144;
        case SQ_IQ2_XXS: return 66;
        case SQ_IQ2_XS:  return 74;
        case SQ_IQ2_S:   return 82;
        case SQ_IQ3_XXS: return 98;
        case SQ_IQ3_S:   return 110;
        case SQ_IQ4_XS:  return 136;
        case SQ_IQ1_S:   return 50;
        case SQ_IQ1_M:   return 56;
        case SQ_RP2_IQ1:    return 100;
        case SQ_RP4_IQ2S:   return 138;
        case SQ_RP4_IQ3S:   return 134;
        case SQ_RP4_IQ3XXS: return 134;
        default:            return 0;
    }
}

static constexpr uint32_t kSignXor4T16[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu,
    0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu,
};
static constexpr uint32_t kSignAdd4T16[16] = {
    0x00000000u, 0x00000001u, 0x00000100u, 0x00000101u,
    0x00010000u, 0x00010001u, 0x00010100u, 0x00010101u,
    0x01000000u, 0x01000001u, 0x01000100u, 0x01000101u,
    0x01010000u, 0x01010001u, 0x01010100u, 0x01010101u,
};

// ---------------------------------------------------------------------------
// Field readers for one row's quantized block in Tile16 layout.
//   block    : first word of the block for the whole 16-row tile
//   byte_off : byte offset of the field within one row's block, as in row-major
//   c        : row within the tile (0..15)
// 16-bit, 32-bit and f16 fields must start at an even byte offset.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint16_t t16_u16(const uint16_t* block, int byte_off, int c) {
    return block[(byte_off >> 1) * 16 + c];
}

__device__ __forceinline__ uint8_t t16_u8(const uint16_t* block, int byte_off, int c) {
    return static_cast<uint8_t>(t16_u16(block, byte_off, c) >> (8 * (byte_off & 1)));
}

// The two halves of a 32-bit field are not adjacent in memory.
__device__ __forceinline__ uint32_t t16_u32(const uint16_t* block, int byte_off, int c) {
    const uint32_t lo = t16_u16(block, byte_off, c);
    const uint32_t hi = t16_u16(block, byte_off + 2, c);
    return lo | (hi << 16);
}

__device__ __forceinline__ float t16_f16(const uint16_t* block, int byte_off, int c) {
    const uint16_t bits = t16_u16(block, byte_off, c);
    __half value;
    __builtin_memcpy(&value, &bits, 2);
    return __half2float(value);
}

__device__ __forceinline__ fp16x8_t floats_to_fp16x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    const __half2 h01 = __floats2half2_rn(v0, v1);
    const __half2 h23 = __floats2half2_rn(v2, v3);
    const __half2 h45 = __floats2half2_rn(v4, v5);
    const __half2 h67 = __floats2half2_rn(v6, v7);
    uint4 pk;
    __builtin_memcpy(&pk.x, &h01, 4);
    __builtin_memcpy(&pk.y, &h23, 4);
    __builtin_memcpy(&pk.z, &h45, 4);
    __builtin_memcpy(&pk.w, &h67, 4);
    fp16x8_t out;
    __builtin_memcpy(&out, &pk, 16);
    return out;
}

__device__ __forceinline__ fp16x8_t signed_pair_to_fp16x8(uint32_t w0, uint32_t w1, float scale) {
    return floats_to_fp16x8(
        static_cast<float>(static_cast<int8_t>(w0 >>  0)) * scale,
        static_cast<float>(static_cast<int8_t>(w0 >>  8)) * scale,
        static_cast<float>(static_cast<int8_t>(w0 >> 16)) * scale,
        static_cast<float>(static_cast<int8_t>(w0 >> 24)) * scale,
        static_cast<float>(static_cast<int8_t>(w1 >>  0)) * scale,
        static_cast<float>(static_cast<int8_t>(w1 >>  8)) * scale,
        static_cast<float>(static_cast<int8_t>(w1 >> 16)) * scale,
        static_cast<float>(static_cast<int8_t>(w1 >> 24)) * scale
    );
}

// R4 repacked blocks store 8 nibbles per (u,h) word with weights 0..3 in
// the even nibbles and weights 4..7 in the odd nibbles. This lets the AMD
// byte-select permute decode both halves directly, without an interleave.
#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ void r4_decode_iq2_pair(
    uint32_t q32, uint32_t& lo4, uint32_t& hi4
) {
    lo4 = __builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, q32 & 0x0F0F0F0Fu);
    hi4 = __builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, (q32 >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t r4_decode_signed4(
    uint32_t nibs,
    uint32_t pos_lo, uint32_t pos_hi,
    uint32_t neg_lo, uint32_t neg_hi
) {
    const uint32_t idx = nibs & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(pos_hi, pos_lo, idx);
    const uint32_t neg = __builtin_amdgcn_perm(neg_hi, neg_lo, idx);
    return __builtin_amdgcn_perm(
        neg, pos,
        0x03020100u | ((nibs & 0x08080808u) >> 1)
    );
}

__device__ __forceinline__ void r4_decode_iq3s_pair(
    uint32_t q32, uint32_t& lo4, uint32_t& hi4
) {
    lo4 = r4_decode_signed4(q32 & 0x0F0F0F0Fu,
        0x07050301u, 0x0F0D0B09u, 0xF9FBFDFFu, 0xF1F3F5F7u);
    hi4 = r4_decode_signed4((q32 >> 4) & 0x0F0F0F0Fu,
        0x07050301u, 0x0F0D0B09u, 0xF9FBFDFFu, 0xF1F3F5F7u);
}

__device__ __forceinline__ void r4_decode_iq3xxs_pair(
    uint32_t q32, uint32_t& lo4, uint32_t& hi4
) {
    lo4 = r4_decode_signed4(q32 & 0x0F0F0F0Fu,
        0x1C140C04u, 0x3E342C24u, 0xE4ECF4FCu, 0xC2CCD4DCu);
    hi4 = r4_decode_signed4((q32 >> 4) & 0x0F0F0F0Fu,
        0x1C140C04u, 0x3E342C24u, 0xE4ECF4FCu, 0xC2CCD4DCu);
}
#else
__device__ __forceinline__ void r4_decode_iq2_pair(
    uint32_t q32, uint32_t& lo4, uint32_t& hi4
) {
    static const int8_t lut[6] = {-43, -25, -8, 8, 25, 43};
    uint32_t out[2] = {0, 0};
    for (int e = 0; e < 8; ++e) {
        const int shift = 4 * ((e & 3) * 2 + (e >> 2));
        const uint32_t code = (q32 >> shift) & 15u;
        const uint32_t v = (code < 6u) ? static_cast<uint32_t>(static_cast<uint8_t>(lut[code])) : 0u;
        out[e >> 2] |= v << (8 * (e & 3));
    }
    lo4 = out[0]; hi4 = out[1];
}

__device__ __forceinline__ void r4_decode_iq3s_pair(
    uint32_t q32, uint32_t& lo4, uint32_t& hi4
) {
    static const int8_t lut[16] = {
        1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15
    };
    uint32_t out[2] = {0, 0};
    for (int e = 0; e < 8; ++e) {
        const int shift = 4 * ((e & 3) * 2 + (e >> 2));
        const uint32_t code = (q32 >> shift) & 15u;
        out[e >> 2] |= static_cast<uint32_t>(static_cast<uint8_t>(lut[code])) << (8 * (e & 3));
    }
    lo4 = out[0]; hi4 = out[1];
}

__device__ __forceinline__ void r4_decode_iq3xxs_pair(
    uint32_t q32, uint32_t& lo4, uint32_t& hi4
) {
    static const int8_t lut[16] = {
        4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62
    };
    uint32_t out[2] = {0, 0};
    for (int e = 0; e < 8; ++e) {
        const int shift = 4 * ((e & 3) * 2 + (e >> 2));
        const uint32_t code = (q32 >> shift) & 15u;
        out[e >> 2] |= static_cast<uint32_t>(static_cast<uint8_t>(lut[code])) << (8 * (e & 3));
    }
    lo4 = out[0]; hi4 = out[1];
}
#endif

__device__ __forceinline__ fp32x8_t wmma_step(
    const _Float16* s_x_row,
    int             u,
    int             h,
    fp16x8_t        wf,
    fp32x8_t        acc
) {
    const fp16x8_t af = *reinterpret_cast<const fp16x8_t*>(s_x_row + u * 16 + h * 8);
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, wf, acc);
#else
    (void)af; (void)wf;
    return acc;
#endif
}

// ============================================================================
// 1. Row-major -> Tile16 repack (load time)
//    One workgroup moves one quantized block of 16 consecutive rows. Threads
//    are numbered in destination order, so each group of 16 threads writes 32
//    contiguous bytes.
// ============================================================================

__global__ __launch_bounds__(256) void repack_tile16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__       dst,
    int32_t                      n_tiles,
    int32_t                      n_blk,
    int32_t                      n_u16
) {
    const int tile = static_cast<int>(blockIdx.x) / n_blk;
    const int jb   = static_cast<int>(blockIdx.x) % n_blk;
    if (tile >= n_tiles) return;

    const size_t dst_base = static_cast<size_t>(blockIdx.x) * n_u16 * 16;
    const int count = n_u16 * 16;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int w = i >> 4;
        const int c = i & 15;
        const size_t src_block = static_cast<size_t>(tile * 16 + c) * n_blk + jb;
        dst[dst_base + i] = src[src_block * n_u16 + w];
    }
}

// ============================================================================
// 2. Hoisted Superblock Emitter for Tile16 (powers BOTH WMMA16 and Dequant16)
//    Calls `emit(u, wf)` for u = 0..15 with superblock & sub-block headers
//    loaded ONCE instead of 16x.
// ============================================================================

template <int QT, typename Emit>
__device__ __forceinline__ void eval_t16_sb256(
    const uint16_t* sb_base,
    int             c,
    int             h,
    const uint32_t* s_xor,
    const uint32_t* s_add,
    const uint32_t* s_u32_lut,
    const uint64_t* s_u64_lut,
    const uint8_t*  s_ksigns,
    const int8_t*   s_iq4nl,
    Emit            emit
) {
    if constexpr (QT == SQ_Q8_0) {
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint16_t* b = sb_base + static_cast<size_t>(ib32) * (17 * 16);
            const float d = t16_f16(b, 0, c);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const int boff = 2 + l * 8;
                const uint16_t w0 = t16_u16(b, boff + 0, c);
                const uint16_t w1 = t16_u16(b, boff + 2, c);
                const uint16_t w2 = t16_u16(b, boff + 4, c);
                const uint16_t w3 = t16_u16(b, boff + 6, c);
                emit(ib32 * 2 + p, floats_to_fp16x8(
                    static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)) * d,
                    static_cast<float>(static_cast<int8_t>(w0 >> 8))    * d,
                    static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)) * d,
                    static_cast<float>(static_cast<int8_t>(w1 >> 8))    * d,
                    static_cast<float>(static_cast<int8_t>(w2 & 0xFFu)) * d,
                    static_cast<float>(static_cast<int8_t>(w2 >> 8))    * d,
                    static_cast<float>(static_cast<int8_t>(w3 & 0xFFu)) * d,
                    static_cast<float>(static_cast<int8_t>(w3 >> 8))    * d
                ));
            }
        }
    } else if constexpr (QT == SQ_Q2_0) {
        #pragma unroll 1
        for (int ib64 = 0; ib64 < 4; ++ib64) {
            const uint16_t* b = sb_base + static_cast<size_t>(ib64) * (9 * 16);
            const float d = t16_f16(b, 0, c);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int sub8 = (q << 1) | h;
                const uint16_t q16 = t16_u16(b, 2 + sub8 * 2, c);
                emit(ib64 * 4 + q, floats_to_fp16x8(
                    static_cast<float>(((q16 >>  0) & 3) - 1) * d,
                    static_cast<float>(((q16 >>  2) & 3) - 1) * d,
                    static_cast<float>(((q16 >>  4) & 3) - 1) * d,
                    static_cast<float>(((q16 >>  6) & 3) - 1) * d,
                    static_cast<float>(((q16 >>  8) & 3) - 1) * d,
                    static_cast<float>(((q16 >> 10) & 3) - 1) * d,
                    static_cast<float>(((q16 >> 12) & 3) - 1) * d,
                    static_cast<float>(((q16 >> 14) & 3) - 1) * d
                ));
            }
        }
    } else if constexpr (QT == SQ_IQ3_S) {
        const float d = t16_f16(sb_base, 0, c);
        const uint32_t sc32 = t16_u32(sb_base, 106, c);
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db = d * static_cast<float>(1 + 2 * ((sc32 >> (4 * ib32)) & 15u));
            const uint32_t qh = t16_u8(sb_base, 66 + ib32, c);
            const uint32_t sg32 = t16_u32(sb_base, 74 + 4 * ib32, c);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const uint8_t sg = static_cast<uint8_t>((sg32 >> (8 * l)) & 0xFFu);
                const uint16_t qs2 = t16_u16(sb_base, 2 + 8 * ib32 + 2 * l, c);
                const uint32_t g1 = s_u32_lut[(qs2 & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = s_u32_lut[(qs2 >> 8)    | ((qh << (7 - 2 * l)) & 256u)];
                emit(ib32 * 2 + p, signed_pair_to_fp16x8(
                    (g1 ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                    (g2 ^ s_xor[sg >> 4])  + s_add[sg >> 4], db
                ));
            }
        }
    } else if constexpr (QT == SQ_IQ3_XXS) {
        const float d = t16_f16(sb_base, 0, c) * 0.5f;
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = t16_u32(sb_base, 66 + 4 * ib32, c);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const uint8_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
                const uint16_t qs2 = t16_u16(sb_base, 2 + 8 * ib32 + 2 * l, c);
                emit(ib32 * 2 + p, signed_pair_to_fp16x8(
                    (s_u32_lut[qs2 & 0xFFu] ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                    (s_u32_lut[qs2 >> 8]    ^ s_xor[sg >> 4])  + s_add[sg >> 4], db
                ));
            }
        }
    } else if constexpr (QT == SQ_IQ2_S) {
        const float d = t16_f16(sb_base, 0, c) * 0.25f;
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc = t16_u8(sb_base, 74 + ib32, c);
            const uint32_t qh = t16_u8(sb_base, 66 + ib32, c);
            const uint32_t qs32 = t16_u32(sb_base, 2 + 4 * ib32, c);
            const uint32_t sg32 = t16_u32(sb_base, 34 + 4 * ib32, c);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const float dl = d * (0.5f + static_cast<float>(p ? (sc >> 4) : (sc & 15)));
                const uint32_t gidx = ((qs32 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
                const uint64_t g64 = s_u64_lut[gidx];
                const uint8_t sg = static_cast<uint8_t>((sg32 >> (8 * l)) & 0xFFu);
                emit(ib32 * 2 + p, signed_pair_to_fp16x8(
                    (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                    (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4], dl
                ));
            }
        }
    } else if constexpr (QT == SQ_IQ2_XS) {
        const float d = t16_f16(sb_base, 0, c) * 0.25f;
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc = t16_u8(sb_base, 66 + ib32, c);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const float db = d * (0.5f + static_cast<float>(p ? (sc >> 4) : (sc & 15)));
                const uint16_t q = t16_u16(sb_base, 2 + 2 * (ib32 * 4 + l), c);
                const uint64_t g64 = s_u64_lut[q & 511u];
                const uint8_t sg = s_ksigns[q >> 9];
                emit(ib32 * 2 + p, signed_pair_to_fp16x8(
                    (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                    (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4], db
                ));
            }
        }
    } else if constexpr (QT == SQ_IQ2_XXS) {
        const float d = t16_f16(sb_base, 0, c) * 0.25f;
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux0 = t16_u32(sb_base, 2 + 8 * ib32, c);
            const uint32_t aux1 = t16_u32(sb_base, 6 + 8 * ib32, c);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const uint64_t g64 = s_u64_lut[(aux0 >> (8 * l)) & 0xFFu];
                const uint8_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
                emit(ib32 * 2 + p, signed_pair_to_fp16x8(
                    (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                    (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4], db
                ));
            }
        }
    } else if constexpr (QT == SQ_IQ1_S) {
        const float d = t16_f16(sb_base, 0, c);
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint16_t qh = t16_u16(sb_base, 34 + 2 * ib32, c);
            const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
            const float delta = (qh & 0x8000u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
            const uint32_t qs32 = t16_u32(sb_base, 2 + 4 * ib32, c);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const uint32_t gidx = ((qs32 >> (8 * l)) & 0xFFu) | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
                const uint64_t g64 = iq1s_grid[gidx];
                emit(ib32 * 2 + p, floats_to_fp16x8(
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >>  0) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >>  8) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 16) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 24) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 32) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 40) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 48) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 56) & 0xFFu)) + delta)
                ));
            }
        }
    } else if constexpr (QT == SQ_IQ1_M) {
        const uint16_t sc0 = t16_u16(sb_base, 48, c), sc1 = t16_u16(sb_base, 50, c);
        const uint16_t sc2 = t16_u16(sb_base, 52, c), sc3 = t16_u16(sb_base, 54, c);
        const uint16_t s16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        __half dh; __builtin_memcpy(&dh, &s16, 2);
        const float d = __half2float(dh);
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint16_t scv = t16_u16(sb_base, 48 + 2 * (ib32 >> 1), c);
            const uint32_t qs32 = t16_u32(sb_base, 4 * ib32, c);
            const uint16_t qh16 = t16_u16(sb_base, 32 + 2 * ib32, c);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const int sh = 6 * (ib32 & 1) + (p ? 3 : 0);
                const float dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
                const uint8_t qh_n = static_cast<uint8_t>((qh16 >> (4 * l)) & 0xFu);
                const uint32_t gidx = ((qs32 >> (8 * l)) & 0xFFu) | (static_cast<uint32_t>(qh_n & 7) << 8);
                const float delta = (qh_n & 8) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
                const uint64_t g64 = iq1s_grid[gidx];
                emit(ib32 * 2 + p, floats_to_fp16x8(
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >>  0) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >>  8) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 16) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 24) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 32) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 40) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 48) & 0xFFu)) + delta),
                    dl * (static_cast<float>(static_cast<int8_t>((g64 >> 56) & 0xFFu)) + delta)
                ));
            }
        }
    } else if constexpr (QT == SQ_RP2_IQ1) {
        const uint32_t dbits = t16_u32(sb_base, 96, c);
        #pragma unroll 1
        for (int u = 0; u < 16; ++u) {
            const int chunk8 = u * 2 + h;
            const uint16_t q16 = t16_u16(sb_base, chunk8 * 2, c);
            const float dl = t16_f16(sb_base, 64 + u * 2, c);
            const float dm1 = ((dbits >> chunk8) & 1u) ? (-SWIK_IQ1S_DELTA - 1.0f) : (SWIK_IQ1S_DELTA - 1.0f);
            emit(u, floats_to_fp16x8(
                dl * (static_cast<float>((q16 >>  0) & 3u) + dm1),
                dl * (static_cast<float>((q16 >>  2) & 3u) + dm1),
                dl * (static_cast<float>((q16 >>  4) & 3u) + dm1),
                dl * (static_cast<float>((q16 >>  6) & 3u) + dm1),
                dl * (static_cast<float>((q16 >>  8) & 3u) + dm1),
                dl * (static_cast<float>((q16 >> 10) & 3u) + dm1),
                dl * (static_cast<float>((q16 >> 12) & 3u) + dm1),
                dl * (static_cast<float>((q16 >> 14) & 3u) + dm1)
            ));
        }
    } else if constexpr (QT == SQ_RP4_IQ2S) {
        const float d = t16_f16(sb_base, 0, c) * 0.25f;
        #pragma unroll 1
        for (int u = 0; u < 16; ++u) {
            const int ib32 = u >> 1;
            const int p    = u & 1;
            const uint8_t sc = t16_u8(sb_base, 2 + ib32, c);
            const float dl = d * (0.5f + static_cast<float>(p ? (sc >> 4) : (sc & 15)));
            const uint32_t q32 = t16_u32(sb_base, 10 + (u * 2 + h) * 4, c);
            uint32_t lo4, hi4;
            r4_decode_iq2_pair(q32, lo4, hi4);
            emit(u, signed_pair_to_fp16x8(lo4, hi4, dl));
        }
    } else if constexpr (QT == SQ_RP4_IQ3S) {
        const float d = t16_f16(sb_base, 0, c);
        const uint32_t sc32 = t16_u32(sb_base, 2, c);
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db_s = d * static_cast<float>(1 + 2 * ((sc32 >> (4 * ib32)) & 15u));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const uint32_t q32 = t16_u32(sb_base, 6 + (ib32 * 4 + l) * 4, c);
                uint32_t lo4, hi4;
                r4_decode_iq3s_pair(q32, lo4, hi4);
                emit(ib32 * 2 + p, signed_pair_to_fp16x8(lo4, hi4, db_s));
            }
        }
    } else if constexpr (QT == SQ_RP4_IQ3XXS) {
        const float d = t16_f16(sb_base, 0, c) * 0.5f;
        const uint32_t sc32 = t16_u32(sb_base, 2, c);
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db_s = d * (0.5f + static_cast<float>((sc32 >> (4 * ib32)) & 15u));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l = (p << 1) | h;
                const uint32_t q32 = t16_u32(sb_base, 6 + (ib32 * 4 + l) * 4, c);
                uint32_t lo4, hi4;
                r4_decode_iq3xxs_pair(q32, lo4, hi4);
                emit(ib32 * 2 + p, signed_pair_to_fp16x8(lo4, hi4, db_s));
            }
        }
    } else if constexpr (QT == SQ_IQ4_XS) {
        const float d = t16_f16(sb_base, 0, c);
        const uint16_t sh = t16_u16(sb_base, 2, c);
        const uint32_t sl32 = t16_u32(sb_base, 4, c);
        #pragma unroll 1
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const int ls = static_cast<int>(((sl32 >> (4 * ib32)) & 15u) | (((sh >> (2 * ib32)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const int boff = 8 + 16 * ib32 + 8 * h;
            const uint16_t w0 = t16_u16(sb_base, boff + 0, c);
            const uint16_t w1 = t16_u16(sb_base, boff + 2, c);
            const uint16_t w2 = t16_u16(sb_base, boff + 4, c);
            const uint16_t w3 = t16_u16(sb_base, boff + 6, c);
            // p = 0 (lo nibble), p = 1 (hi nibble) — reuses w0..w3!
            emit(ib32 * 2 + 0, floats_to_fp16x8(
                dl * static_cast<float>(s_iq4nl[(w0 & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w0 >> 8) & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[(w1 & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w1 >> 8) & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[(w2 & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w2 >> 8) & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[(w3 & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w3 >> 8) & 0x0Fu)])
            ));
            emit(ib32 * 2 + 1, floats_to_fp16x8(
                dl * static_cast<float>(s_iq4nl[((w0 >> 4)  & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w0 >> 12) & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w1 >> 4)  & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w1 >> 12) & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w2 >> 4)  & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w2 >> 12) & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w3 >> 4)  & 0x0Fu)]),
                dl * static_cast<float>(s_iq4nl[((w3 >> 12) & 0x0Fu)])
            ));
        }
    } else if constexpr (QT == SQ_Q4_K) {
        const float d = t16_f16(sb_base, 0, c);
        const float mn = t16_f16(sb_base, 2, c);
        const uint32_t sc0 = t16_u32(sb_base, 4, c);
        const uint32_t sc1 = t16_u32(sb_base, 8, c);
        const uint32_t sc2 = t16_u32(sb_base, 12, c);
        #pragma unroll 1
        for (int j64 = 0; j64 < 4; ++j64) {
            uint8_t s0, m0, s1, m1;
            const int j0 = 2 * j64;
            const int j1 = j0 + 1;
            if (j0 < 4) {
                s0 = (sc0 >> (8 * j0)) & 63u;
                m0 = (sc1 >> (8 * j0)) & 63u;
                s1 = (sc0 >> (8 * j1)) & 63u;
                m1 = (sc1 >> (8 * j1)) & 63u;
            } else {
                const int k0 = j0 - 4, k1 = j1 - 4;
                const uint8_t b0 = (sc2 >> (8 * k0)) & 0xFFu;
                const uint8_t b1 = (sc2 >> (8 * k1)) & 0xFFu;
                s0 = (b0 & 0x0Fu) | ((((sc0 >> (8 * k0)) >> 6) & 3u) << 4);
                m0 = (b0 >> 4)    | ((((sc1 >> (8 * k0)) >> 6) & 3u) << 4);
                s1 = (b1 & 0x0Fu) | ((((sc0 >> (8 * k1)) >> 6) & 3u) << 4);
                m1 = (b1 >> 4)    | ((((sc1 >> (8 * k1)) >> 6) & 3u) << 4);
            }
            const float dl0 = d * static_cast<float>(s0), ml0 = mn * static_cast<float>(m0);
            const float dl1 = d * static_cast<float>(s1), ml1 = mn * static_cast<float>(m1);
            // Load 2x 8-byte groups once and emit lo nibbles (u=4*j64+p) then hi nibbles (u=4*j64+2+p)
            const int boff0 = 16 + 32 * j64 + 8 * h;
            const int boff1 = boff0 + 16;
            const uint16_t a0 = t16_u16(sb_base, boff0 + 0, c), a1 = t16_u16(sb_base, boff0 + 2, c);
            const uint16_t a2 = t16_u16(sb_base, boff0 + 4, c), a3 = t16_u16(sb_base, boff0 + 6, c);
            const uint16_t b0 = t16_u16(sb_base, boff1 + 0, c), b1 = t16_u16(sb_base, boff1 + 2, c);
            const uint16_t b2 = t16_u16(sb_base, boff1 + 4, c), b3 = t16_u16(sb_base, boff1 + 6, c);
            emit(j64 * 4 + 0, floats_to_fp16x8(
                fmaf(dl0, static_cast<float>(a0 & 15u), -ml0), fmaf(dl0, static_cast<float>((a0 >> 8) & 15u), -ml0),
                fmaf(dl0, static_cast<float>(a1 & 15u), -ml0), fmaf(dl0, static_cast<float>((a1 >> 8) & 15u), -ml0),
                fmaf(dl0, static_cast<float>(a2 & 15u), -ml0), fmaf(dl0, static_cast<float>((a2 >> 8) & 15u), -ml0),
                fmaf(dl0, static_cast<float>(a3 & 15u), -ml0), fmaf(dl0, static_cast<float>((a3 >> 8) & 15u), -ml0)
            ));
            emit(j64 * 4 + 1, floats_to_fp16x8(
                fmaf(dl0, static_cast<float>(b0 & 15u), -ml0), fmaf(dl0, static_cast<float>((b0 >> 8) & 15u), -ml0),
                fmaf(dl0, static_cast<float>(b1 & 15u), -ml0), fmaf(dl0, static_cast<float>((b1 >> 8) & 15u), -ml0),
                fmaf(dl0, static_cast<float>(b2 & 15u), -ml0), fmaf(dl0, static_cast<float>((b2 >> 8) & 15u), -ml0),
                fmaf(dl0, static_cast<float>(b3 & 15u), -ml0), fmaf(dl0, static_cast<float>((b3 >> 8) & 15u), -ml0)
            ));
            emit(j64 * 4 + 2, floats_to_fp16x8(
                fmaf(dl1, static_cast<float>((a0 >> 4) & 15u), -ml1), fmaf(dl1, static_cast<float>(a0 >> 12), -ml1),
                fmaf(dl1, static_cast<float>((a1 >> 4) & 15u), -ml1), fmaf(dl1, static_cast<float>(a1 >> 12), -ml1),
                fmaf(dl1, static_cast<float>((a2 >> 4) & 15u), -ml1), fmaf(dl1, static_cast<float>(a2 >> 12), -ml1),
                fmaf(dl1, static_cast<float>((a3 >> 4) & 15u), -ml1), fmaf(dl1, static_cast<float>(a3 >> 12), -ml1)
            ));
            emit(j64 * 4 + 3, floats_to_fp16x8(
                fmaf(dl1, static_cast<float>((b0 >> 4) & 15u), -ml1), fmaf(dl1, static_cast<float>(b0 >> 12), -ml1),
                fmaf(dl1, static_cast<float>((b1 >> 4) & 15u), -ml1), fmaf(dl1, static_cast<float>(b1 >> 12), -ml1),
                fmaf(dl1, static_cast<float>((b2 >> 4) & 15u), -ml1), fmaf(dl1, static_cast<float>(b2 >> 12), -ml1),
                fmaf(dl1, static_cast<float>((b3 >> 4) & 15u), -ml1), fmaf(dl1, static_cast<float>(b3 >> 12), -ml1)
            ));
        }
    } else if constexpr (QT == SQ_Q2_K) {
        const float d = t16_f16(sb_base, 80, c);
        const float mn = t16_f16(sb_base, 82, c);
        #pragma unroll 1
        for (int n128 = 0; n128 < 2; ++n128) {
            const uint32_t sc_lo = t16_u32(sb_base, n128 * 8 + 0, c);
            const uint32_t sc_hi = t16_u32(sb_base, n128 * 8 + 4, c);
            // Load 2x 8-byte groups once for all 4 bit-shifts j=0..3!
            const int boff0 = 16 + n128 * 32 + 8 * h;
            const int boff1 = boff0 + 16;
            const uint16_t a0 = t16_u16(sb_base, boff0 + 0, c), a1 = t16_u16(sb_base, boff0 + 2, c);
            const uint16_t a2 = t16_u16(sb_base, boff0 + 4, c), a3 = t16_u16(sb_base, boff0 + 6, c);
            const uint16_t b0 = t16_u16(sb_base, boff1 + 0, c), b1 = t16_u16(sb_base, boff1 + 2, c);
            const uint16_t b2 = t16_u16(sb_base, boff1 + 4, c), b3 = t16_u16(sb_base, boff1 + 6, c);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t scw = (j < 2) ? (sc_lo >> (16 * j)) : (sc_hi >> (16 * (j - 2)));
                const uint8_t s0 = scw & 0xFFu, s1 = (scw >> 8) & 0xFFu;
                const float dl0 = d * static_cast<float>(s0 & 15u), ml0 = mn * static_cast<float>(s0 >> 4);
                const float dl1 = d * static_cast<float>(s1 & 15u), ml1 = mn * static_cast<float>(s1 >> 4);
                const int sh = 2 * j;
                emit(n128 * 8 + j * 2 + 0, floats_to_fp16x8(
                    fmaf(dl0, static_cast<float>((a0 >> sh) & 3u), -ml0), fmaf(dl0, static_cast<float>((a0 >> (8 + sh)) & 3u), -ml0),
                    fmaf(dl0, static_cast<float>((a1 >> sh) & 3u), -ml0), fmaf(dl0, static_cast<float>((a1 >> (8 + sh)) & 3u), -ml0),
                    fmaf(dl0, static_cast<float>((a2 >> sh) & 3u), -ml0), fmaf(dl0, static_cast<float>((a2 >> (8 + sh)) & 3u), -ml0),
                    fmaf(dl0, static_cast<float>((a3 >> sh) & 3u), -ml0), fmaf(dl0, static_cast<float>((a3 >> (8 + sh)) & 3u), -ml0)
                ));
                emit(n128 * 8 + j * 2 + 1, floats_to_fp16x8(
                    fmaf(dl1, static_cast<float>((b0 >> sh) & 3u), -ml1), fmaf(dl1, static_cast<float>((b0 >> (8 + sh)) & 3u), -ml1),
                    fmaf(dl1, static_cast<float>((b1 >> sh) & 3u), -ml1), fmaf(dl1, static_cast<float>((b1 >> (8 + sh)) & 3u), -ml1),
                    fmaf(dl1, static_cast<float>((b2 >> sh) & 3u), -ml1), fmaf(dl1, static_cast<float>((b2 >> (8 + sh)) & 3u), -ml1),
                    fmaf(dl1, static_cast<float>((b3 >> sh) & 3u), -ml1), fmaf(dl1, static_cast<float>((b3 >> (8 + sh)) & 3u), -ml1)
                ));
            }
        }
    } else if constexpr (QT == SQ_Q3_K) {
        const float d = t16_f16(sb_base, 108, c);
        const uint32_t s_lo0 = t16_u32(sb_base, 96, c);
        const uint32_t s_lo1 = t16_u32(sb_base, 100, c);
        const uint32_t s_hi  = t16_u32(sb_base, 104, c);
        // Load hmask bytes ONCE (reused across both n128=0 and n128=1, all 4 j!)
        const int hoff0 = 8 * h;
        const int hoff1 = hoff0 + 16;
        const uint16_t ha0 = t16_u16(sb_base, hoff0 + 0, c), ha1 = t16_u16(sb_base, hoff0 + 2, c);
        const uint16_t ha2 = t16_u16(sb_base, hoff0 + 4, c), ha3 = t16_u16(sb_base, hoff0 + 6, c);
        const uint16_t hb0 = t16_u16(sb_base, hoff1 + 0, c), hb1 = t16_u16(sb_base, hoff1 + 2, c);
        const uint16_t hb2 = t16_u16(sb_base, hoff1 + 4, c), hb3 = t16_u16(sb_base, hoff1 + 6, c);
        auto get_sc = [&](int is) -> float {
            const uint32_t lo_w = ((is & 7) < 4) ? s_lo0 : s_lo1;
            const int bshift = 8 * (is & 3) + ((is >= 8) ? 4 : 0);
            const uint32_t sc_lo = (lo_w >> bshift) & 0x0Fu;
            const uint32_t sc_hi = (s_hi >> (8 * (is & 3) + 2 * (is >> 2))) & 0x03u;
            return d * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
        };
        #pragma unroll 1
        for (int n128 = 0; n128 < 2; ++n128) {
            const int qoff0 = 32 + n128 * 32 + 8 * h;
            const int qoff1 = qoff0 + 16;
            const uint16_t qa0 = t16_u16(sb_base, qoff0 + 0, c), qa1 = t16_u16(sb_base, qoff0 + 2, c);
            const uint16_t qa2 = t16_u16(sb_base, qoff0 + 4, c), qa3 = t16_u16(sb_base, qoff0 + 6, c);
            const uint16_t qb0 = t16_u16(sb_base, qoff1 + 0, c), qb1 = t16_u16(sb_base, qoff1 + 2, c);
            const uint16_t qb2 = t16_u16(sb_base, qoff1 + 4, c), qb3 = t16_u16(sb_base, qoff1 + 6, c);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float dl0 = get_sc(n128 * 8 + j * 2 + 0);
                const float dl1 = get_sc(n128 * 8 + j * 2 + 1);
                const int sh = 2 * j;
                const uint8_t m_bit = static_cast<uint8_t>(1u << (n128 * 4 + j));
                auto q3v = [&](uint8_t qb, uint8_t hb, float dl) -> float {
                    return dl * static_cast<float>(static_cast<int>((qb >> sh) & 3) - ((hb & m_bit) ? 0 : 4));
                };
                emit(n128 * 8 + j * 2 + 0, floats_to_fp16x8(
                    q3v(qa0 & 0xFFu, ha0 & 0xFFu, dl0), q3v(qa0 >> 8, ha0 >> 8, dl0),
                    q3v(qa1 & 0xFFu, ha1 & 0xFFu, dl0), q3v(qa1 >> 8, ha1 >> 8, dl0),
                    q3v(qa2 & 0xFFu, ha2 & 0xFFu, dl0), q3v(qa2 >> 8, ha2 >> 8, dl0),
                    q3v(qa3 & 0xFFu, ha3 & 0xFFu, dl0), q3v(qa3 >> 8, ha3 >> 8, dl0)
                ));
                emit(n128 * 8 + j * 2 + 1, floats_to_fp16x8(
                    q3v(qb0 & 0xFFu, hb0 & 0xFFu, dl1), q3v(qb0 >> 8, hb0 >> 8, dl1),
                    q3v(qb1 & 0xFFu, hb1 & 0xFFu, dl1), q3v(qb1 >> 8, hb1 >> 8, dl1),
                    q3v(qb2 & 0xFFu, hb2 & 0xFFu, dl1), q3v(qb2 >> 8, hb2 >> 8, dl1),
                    q3v(qb3 & 0xFFu, hb3 & 0xFFu, dl1), q3v(qb3 >> 8, hb3 >> 8, dl1)
                ));
            }
        }
    }
}

// ============================================================================
// 3. FP16 WMMA verify kernel: y[m, n] = x[m, k] * W[n, k]^T, m <= 16
//
//    Grid (ceil(n / 128), 1, nsk), 256 threads. Each wave owns one 16-row tile
//    of W; all 8 waves share the activations, staged in LDS one 256-wide K step
//    at a time in two buffers, so the next step is fetched while the current
//    one is consumed. With nsk > 1, slice z covers part of K and writes partial
//    sums to y_out[z * m * n ...].
//
//    WMMA operands (lane c + 16h): A holds token c, B holds weight row c, both
//    at K = u * 16 + h * 8 + 0..7. The accumulator holds tokens h * 8 + 0..7
//    of output column c.
// ============================================================================

template <int QT, int BLK_BYTES>
__global__ __launch_bounds__(256, 2) void matmul_quant_wmma16_f16_kernel(
    const _Float16* __restrict__ x,      // [m, k]
    const uint16_t* __restrict__ w_t16,
    float* __restrict__          y_out,  // [nsk, m, n]
    int32_t                      m,
    int32_t                      n,
    int32_t                      k,
    int32_t                      nsk
) {
    constexpr bool kNeedsSign = (QT == SQ_IQ3_XXS || QT == SQ_IQ3_S || QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ2_S);
    // 256 elements plus 8 of padding: keeps rows 16-byte aligned and spreads
    // the lanes' reads of different rows over different LDS banks.
    constexpr int kXStride = 264;

    __shared__ _Float16 s_x[2][16][kXStride] __attribute__((aligned(16)));
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == SQ_IQ3_XXS) ? 256 : ((QT == SQ_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == SQ_IQ2_XXS) ? 256 : ((QT == SQ_IQ2_XS) ? 512 : ((QT == SQ_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == SQ_IQ4_XS) ? 16 : 1];

    const int tid = static_cast<int>(threadIdx.x);

    // Decode tables; published by the first barrier below.
    if constexpr (kNeedsSign) {
        if (tid < 16) {
            s_xor[tid] = kSignXor4T16[tid];
            s_add[tid] = kSignAdd4T16[tid];
        }
    }
    if constexpr (QT == SQ_IQ3_XXS) {
        for (int i = tid; i < 256; i += 256) s_u32_lut[i] = iq3xxs_grid[i];
    } else if constexpr (QT == SQ_IQ3_S) {
        for (int i = tid; i < 512; i += 256) s_u32_lut[i] = iq3s_grid[i];
    } else if constexpr (QT == SQ_IQ2_XXS) {
        for (int i = tid; i < 256; i += 256) s_u64_lut[i] = iq2xxs_grid[i];
    } else if constexpr (QT == SQ_IQ2_XS) {
        for (int i = tid; i < 512; i += 256) s_u64_lut[i] = iq2xs_grid[i];
    } else if constexpr (QT == SQ_IQ2_S) {
        for (int i = tid; i < 1024; i += 256) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ3_XXS) {
        if (tid < 128) s_ksigns[tid] = ksigns_iq2xs[tid];
    }
    if constexpr (QT == SQ_IQ4_XS) {
        if (tid < 16) s_iq4nl[tid] = kvalues_iq4nl[tid];
    }

    const int n_sb256  = k >> 8;
    const int kz       = static_cast<int>(blockIdx.z);
    const int sb_begin = (kz * n_sb256) / nsk;
    const int sb_end   = ((kz + 1) * n_sb256) / nsk;

    // 16 rows x 32 vectors of 8 fp16: two vectors per thread. Rows >= m are
    // zero so that unused accumulator rows stay finite.
    auto stage_x = [&](int buf, int sb) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int v    = tid + 256 * r;
            const int t    = v >> 5;
            const int col8 = (v & 31) * 8;
            uint4 pk = {0u, 0u, 0u, 0u};
            if (t < m) {
                pk = *reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(t) * k + static_cast<size_t>(sb) * 256 + col8);
            }
            *reinterpret_cast<uint4*>(&s_x[buf][t][col8]) = pk;
        }
    };

    stage_x(0, sb_begin);
    LDS_BARRIER();

    const int lane = tid & 31;
    const int c    = lane & 15;
    const int h    = lane >> 4;
    const int tile = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    const int row  = tile * 16 + c;
    const bool active = tile < (n >> 4);   // uniform within a wave

    constexpr int kSubPer256 = (QT == SQ_Q8_0) ? 8 : ((QT == SQ_Q2_0) ? 4 : 1);
    constexpr size_t kSb256U16 = static_cast<size_t>(kSubPer256) * (BLK_BYTES / 2) * 16;

    fp32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = sb_begin; sb < sb_end; ++sb) {
        const int buf = (sb - sb_begin) & 1;
        const bool more = sb + 1 < sb_end;   // uniform across the workgroup
        if (more) stage_x(buf ^ 1, sb + 1);

        if (active) {
            const uint16_t* sb_base =
                w_t16 + (static_cast<size_t>(tile) * n_sb256 + sb) * kSb256U16;
            const _Float16* s_x_row = &s_x[buf][c][0];
            eval_t16_sb256<QT>(
                sb_base, c, h,
                s_xor, s_add, s_u32_lut, s_u64_lut, s_ksigns, s_iq4nl,
                [&](int u, fp16x8_t wf) {
                    acc = wmma_step(s_x_row, u, h, wf, acc);
                }
            );
        }

        // Publishes the staged step and releases the buffer just consumed.
        if (more) LDS_BARRIER();
    }

    if (active) {
        float* y_slice = y_out + static_cast<size_t>(kz) * m * n;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = h * 8 + e;
            if (t < m) y_slice[static_cast<size_t>(t) * n + row] = acc[e];
        }
    }
}

__global__ __launch_bounds__(256) void sum_splitk_partials_f32_kernel(
    const float* __restrict__ partials,
    float* __restrict__       out,
    int32_t                   nsk,
    int64_t                   total
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float s = partials[idx];
    for (int k = 1; k < nsk; ++k) {
        s += partials[static_cast<size_t>(k) * total + idx];
    }
    out[idx] = s;
}

// ============================================================================
// 4. Tile16 -> Row-Major F16 Dequantizer (keeps Prefill fast in Tile16 mode)
// ============================================================================

template <int QT, int BLK_BYTES>
__global__ __launch_bounds__(256, 2) void dequantize_tile16_row_f16_kernel(
    const uint16_t* __restrict__ w_t16,
    uint16_t* __restrict__       dst_f16,
    int32_t                      rows,
    int32_t                      cols
) {
    constexpr bool kNeedsSign = (QT == SQ_IQ3_XXS || QT == SQ_IQ3_S || QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ2_S);
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == SQ_IQ3_XXS) ? 256 : ((QT == SQ_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == SQ_IQ2_XXS) ? 256 : ((QT == SQ_IQ2_XS) ? 512 : ((QT == SQ_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == SQ_IQ4_XS) ? 16 : 1];

    if constexpr (kNeedsSign) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4T16[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4T16[threadIdx.x];
        }
    }
    if constexpr (QT == SQ_IQ3_XXS) {
        s_u32_lut[threadIdx.x] = iq3xxs_grid[threadIdx.x];
    } else if constexpr (QT == SQ_IQ3_S) {
        s_u32_lut[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_u32_lut[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    } else if constexpr (QT == SQ_IQ2_XXS) {
        s_u64_lut[threadIdx.x] = iq2xxs_grid[threadIdx.x];
    } else if constexpr (QT == SQ_IQ2_XS) {
        s_u64_lut[threadIdx.x] = iq2xs_grid[threadIdx.x];
        s_u64_lut[threadIdx.x + 256] = iq2xs_grid[threadIdx.x + 256];
    } else if constexpr (QT == SQ_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += 256) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ3_XXS) {
        if (threadIdx.x < 128) s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == SQ_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    if constexpr (kNeedsSign || QT == SQ_IQ4_XS) {
        LDS_BARRIER();
    }

    const int n_tiles = rows >> 4;
    const int n_sb256 = cols >> 8;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int c       = lane & 15;
    const int h       = lane >> 4;
    const int64_t tile_sb = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (tile_sb >= static_cast<int64_t>(n_tiles) * n_sb256) return;

    const int tile = static_cast<int>(tile_sb / n_sb256);
    const int sb   = static_cast<int>(tile_sb - static_cast<int64_t>(tile) * n_sb256);
    const int row  = tile * 16 + c;

    constexpr int kSubPer256 = (QT == SQ_Q8_0) ? 8 : ((QT == SQ_Q2_0) ? 4 : 1);
    constexpr size_t kSb256U16 = static_cast<size_t>(kSubPer256) * (BLK_BYTES / 2) * 16;
    const uint16_t* sb_base = w_t16 + tile_sb * kSb256U16;
    uint16_t* dst_row = dst_f16 + static_cast<size_t>(row) * cols + sb * 256;

    eval_t16_sb256<QT>(
        sb_base, c, h,
        s_xor, s_add, s_u32_lut, s_u64_lut, s_ksigns, s_iq4nl,
        [&](int u, fp16x8_t wf) {
            uint4 pk;
            __builtin_memcpy(&pk, &wf, 16);
            *reinterpret_cast<uint4*>(dst_row + u * 16 + h * 8) = pk;
        }
    );
}

// 4 waves/WG (128 threads), 32 KB LDS staging for 1-pass per-256-block int8 quantization.
template <int QT, int BLK_BYTES>
__global__ __launch_bounds__(128, 2) void dequantize_tile16_row_i8_blk256_kernel(
    const uint16_t* __restrict__ w_t16,
    int8_t* __restrict__         dst_i8,
    float* __restrict__          dst_scales,
    int32_t                      rows,
    int32_t                      cols
) {
    constexpr bool kNeedsSign = (QT == SQ_IQ3_XXS || QT == SQ_IQ3_S || QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ2_S);
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == SQ_IQ3_XXS) ? 256 : ((QT == SQ_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == SQ_IQ2_XXS) ? 256 : ((QT == SQ_IQ2_XS) ? 512 : ((QT == SQ_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == SQ_IQ4_XS) ? 16 : 1];
    __shared__ _Float16 s_tmp[4][16][256];

    if constexpr (kNeedsSign) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4T16[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4T16[threadIdx.x];
        }
    }
    if constexpr (QT == SQ_IQ3_XXS) {
        for (int i = threadIdx.x; i < 256; i += 128) s_u32_lut[i] = iq3xxs_grid[i];
    } else if constexpr (QT == SQ_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += 128) s_u32_lut[i] = iq3s_grid[i];
    } else if constexpr (QT == SQ_IQ2_XXS) {
        for (int i = threadIdx.x; i < 256; i += 128) s_u64_lut[i] = iq2xxs_grid[i];
    } else if constexpr (QT == SQ_IQ2_XS) {
        for (int i = threadIdx.x; i < 512; i += 128) s_u64_lut[i] = iq2xs_grid[i];
    } else if constexpr (QT == SQ_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += 128) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ3_XXS) {
        s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == SQ_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    if constexpr (kNeedsSign || QT == SQ_IQ4_XS) {
        LDS_BARRIER();
    }

    const int n_tiles = rows >> 4;
    const int n_sb256 = cols >> 8;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int c       = lane & 15;
    const int h       = lane >> 4;
    const int64_t tile_sb = static_cast<int64_t>(blockIdx.x) * 4 + wave_id;
    if (tile_sb >= static_cast<int64_t>(n_tiles) * n_sb256) return;

    const int tile = static_cast<int>(tile_sb / n_sb256);
    const int sb   = static_cast<int>(tile_sb - static_cast<int64_t>(tile) * n_sb256);
    const int row  = tile * 16 + c;

    constexpr int kSubPer256 = (QT == SQ_Q8_0) ? 8 : ((QT == SQ_Q2_0) ? 4 : 1);
    constexpr size_t kSb256U16 = static_cast<size_t>(kSubPer256) * (BLK_BYTES / 2) * 16;
    const uint16_t* sb_base = w_t16 + tile_sb * kSb256U16;

    float amax = 0.0f;
    eval_t16_sb256<QT>(
        sb_base, c, h,
        s_xor, s_add, s_u32_lut, s_u64_lut, s_ksigns, s_iq4nl,
        [&](int u, fp16x8_t wf) {
            uint4 pk;
            __builtin_memcpy(&pk, &wf, 16);
            *reinterpret_cast<uint4*>(&s_tmp[wave_id][c][u * 16 + h * 8]) = pk;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                amax = fmaxf(amax, fabsf(static_cast<float>(wf[e])));
            }
        }
    );

    // Combine h=0 and h=1 for the same row c (lane ^ 16)
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    const float scale = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int8_t* dst_row = dst_i8 + static_cast<size_t>(row) * cols + sb * 256;
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        const fp16x8_t wf = *reinterpret_cast<const fp16x8_t*>(&s_tmp[wave_id][c][u * 16 + h * 8]);
        uint2 pk;
        int8_t* p8 = reinterpret_cast<int8_t*>(&pk);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            p8[e] = static_cast<int8_t>(__float2int_rn(static_cast<float>(wf[e]) * inv_s));
        }
        *reinterpret_cast<uint2*>(dst_row + u * 16 + h * 8) = pk;
    }
    if (h == 0) {
        dst_scales[static_cast<size_t>(row) * n_sb256 + sb] = scale;
    }
}

} // namespace

extern "C" {

int32_t my_hip_repack_tile16(
    const uint8_t* src,
    uint8_t*       dst,
    int32_t        quant_type,
    int32_t        rows,
    int32_t        cols,
    void*          stream
) {
    const int blk_elems = sq_block_elems(quant_type);
    const int blk_bytes = sq_block_bytes(quant_type);
    if (blk_bytes == 0 || (blk_bytes & 1) != 0 || (rows & 15) != 0 || (cols % blk_elems) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int n_tiles = rows >> 4;
    const int n_sb    = cols / blk_elems;
    const int n_u16   = blk_bytes >> 1;
    const int64_t total_tile_sb = static_cast<int64_t>(n_tiles) * n_sb;
    if (total_tile_sb <= 0) return static_cast<int32_t>(hipErrorInvalidValue);

    hipLaunchKernelGGL(
        repack_tile16_kernel,
        dim3(static_cast<unsigned int>(total_tile_sb)),
        dim3(256),
        0,
        static_cast<hipStream_t>(stream),
        reinterpret_cast<const uint16_t*>(src),
        reinterpret_cast<uint16_t*>(dst),
        n_tiles, n_sb, n_u16
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_quant_wmma16_f16(
    const uint16_t* x_f16,
    const uint8_t*  w_t16,
    float*          y,
    float*          splitk_scratch,
    int32_t         quant_type,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
) {
    if (m <= 0 || m > 16 || n <= 0 || (n & 15) != 0 || k <= 0 || (k & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int n_sb256 = k >> 8;
    int nsk = 1;
    if (splitk_scratch != nullptr) {
        if (n <= 1024) {
            nsk = (n_sb256 >= 16) ? 8 : ((n_sb256 >= 8) ? 4 : 1);
        } else if (n <= 2048) {
            nsk = (n_sb256 >= 16) ? 4 : ((n_sb256 >= 8) ? 2 : 1);
        } else if (n <= 8192 && n_sb256 >= 16) {
            nsk = 2;
        }
        if (nsk > n_sb256) nsk = n_sb256;
        if (nsk < 1) nsk = 1;
    }

    float* kernel_out = (nsk > 1) ? splitk_scratch : y;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((n + 127) / 128), 1, static_cast<unsigned int>(nsk));
    hipStream_t st = static_cast<hipStream_t>(stream);

#define LAUNCH_WMMA16(QT, BB) \
    hipLaunchKernelGGL( \
        (matmul_quant_wmma16_f16_kernel<QT, BB>), \
        grid, block, 0, st, \
        reinterpret_cast<const _Float16*>(x_f16), \
        reinterpret_cast<const uint16_t*>(w_t16), \
        kernel_out, m, n, k, nsk \
    )

    switch (quant_type) {
        case SQ_Q8_0:    LAUNCH_WMMA16(SQ_Q8_0,    34);  break;
        case SQ_Q2_0:    LAUNCH_WMMA16(SQ_Q2_0,    18);  break;
        case SQ_Q2_K:    LAUNCH_WMMA16(SQ_Q2_K,    84);  break;
        case SQ_Q3_K:    LAUNCH_WMMA16(SQ_Q3_K,    110); break;
        case SQ_Q4_K:    LAUNCH_WMMA16(SQ_Q4_K,    144); break;
        case SQ_IQ2_XXS: LAUNCH_WMMA16(SQ_IQ2_XXS, 66);  break;
        case SQ_IQ2_XS:  LAUNCH_WMMA16(SQ_IQ2_XS,  74);  break;
        case SQ_IQ2_S:   LAUNCH_WMMA16(SQ_IQ2_S,   82);  break;
        case SQ_IQ3_XXS: LAUNCH_WMMA16(SQ_IQ3_XXS, 98);  break;
        case SQ_IQ3_S:   LAUNCH_WMMA16(SQ_IQ3_S,   110); break;
        case SQ_IQ4_XS:  LAUNCH_WMMA16(SQ_IQ4_XS,  136); break;
        case SQ_IQ1_S:   LAUNCH_WMMA16(SQ_IQ1_S,   50);  break;
        case SQ_IQ1_M:   LAUNCH_WMMA16(SQ_IQ1_M,   56);  break;
        case SQ_RP2_IQ1:    LAUNCH_WMMA16(SQ_RP2_IQ1,    100); break;
        case SQ_RP4_IQ2S:   LAUNCH_WMMA16(SQ_RP4_IQ2S,   138); break;
        case SQ_RP4_IQ3S:   LAUNCH_WMMA16(SQ_RP4_IQ3S,   134); break;
        case SQ_RP4_IQ3XXS: LAUNCH_WMMA16(SQ_RP4_IQ3XXS, 134); break;
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
#undef LAUNCH_WMMA16

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int32_t>(err);

    if (nsk > 1) {
        const int64_t total = static_cast<int64_t>(m) * n;
        hipLaunchKernelGGL(
            sum_splitk_partials_f32_kernel,
            dim3(static_cast<unsigned int>((total + 255) / 256)),
            dim3(256),
            0, st,
            splitk_scratch, y, nsk, total
        );
        err = hipGetLastError();
    }
    return static_cast<int32_t>(err);
}

int32_t my_hip_dequantize_tile16_row_f16(
    const uint8_t* w_t16,
    uint16_t*      dst_f16,
    int32_t        quant_type,
    int32_t        rows,
    int32_t        cols,
    void*          stream
) {
    if (rows <= 0 || (rows & 15) != 0 || cols <= 0 || (cols & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int64_t total_tile_sb = static_cast<int64_t>(rows >> 4) * (cols >> 8);
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((total_tile_sb + 7) / 8));
    hipStream_t st = static_cast<hipStream_t>(stream);

#define LAUNCH_DEQ_T16(QT, BB) \
    hipLaunchKernelGGL( \
        (dequantize_tile16_row_f16_kernel<QT, BB>), \
        grid, block, 0, st, \
        reinterpret_cast<const uint16_t*>(w_t16), \
        dst_f16, rows, cols \
    )

    switch (quant_type) {
        case SQ_Q8_0:    LAUNCH_DEQ_T16(SQ_Q8_0,    34);  break;
        case SQ_Q2_0:    LAUNCH_DEQ_T16(SQ_Q2_0,    18);  break;
        case SQ_Q2_K:    LAUNCH_DEQ_T16(SQ_Q2_K,    84);  break;
        case SQ_Q3_K:    LAUNCH_DEQ_T16(SQ_Q3_K,    110); break;
        case SQ_Q4_K:    LAUNCH_DEQ_T16(SQ_Q4_K,    144); break;
        case SQ_IQ2_XXS: LAUNCH_DEQ_T16(SQ_IQ2_XXS, 66);  break;
        case SQ_IQ2_XS:  LAUNCH_DEQ_T16(SQ_IQ2_XS,  74);  break;
        case SQ_IQ2_S:   LAUNCH_DEQ_T16(SQ_IQ2_S,   82);  break;
        case SQ_IQ3_XXS: LAUNCH_DEQ_T16(SQ_IQ3_XXS, 98);  break;
        case SQ_IQ3_S:   LAUNCH_DEQ_T16(SQ_IQ3_S,   110); break;
        case SQ_IQ4_XS:  LAUNCH_DEQ_T16(SQ_IQ4_XS,  136); break;
        case SQ_IQ1_S:   LAUNCH_DEQ_T16(SQ_IQ1_S,   50);  break;
        case SQ_IQ1_M:   LAUNCH_DEQ_T16(SQ_IQ1_M,   56);  break;
        case SQ_RP2_IQ1:    LAUNCH_DEQ_T16(SQ_RP2_IQ1,    100); break;
        case SQ_RP4_IQ2S:   LAUNCH_DEQ_T16(SQ_RP4_IQ2S,   138); break;
        case SQ_RP4_IQ3S:   LAUNCH_DEQ_T16(SQ_RP4_IQ3S,   134); break;
        case SQ_RP4_IQ3XXS: LAUNCH_DEQ_T16(SQ_RP4_IQ3XXS, 134); break;
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
#undef LAUNCH_DEQ_T16

    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dequantize_tile16_row_i8_blk256(
    const uint8_t* w_t16,
    int8_t*        dst_i8,
    float*         dst_scales,
    int32_t        quant_type,
    int32_t        rows,
    int32_t        cols,
    void*          stream
) {
    if (rows <= 0 || (rows & 15) != 0 || cols <= 0 || (cols & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int64_t total_tile_sb = static_cast<int64_t>(rows >> 4) * (cols >> 8);
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned int>((total_tile_sb + 3) / 4));
    hipStream_t st = static_cast<hipStream_t>(stream);

#define LAUNCH_DEQ_T16_I8(QT, BB) \
    hipLaunchKernelGGL( \
        (dequantize_tile16_row_i8_blk256_kernel<QT, BB>), \
        grid, block, 0, st, \
        reinterpret_cast<const uint16_t*>(w_t16), \
        dst_i8, dst_scales, rows, cols \
    )

    switch (quant_type) {
        case SQ_Q8_0:    LAUNCH_DEQ_T16_I8(SQ_Q8_0,    34);  break;
        case SQ_Q2_0:    LAUNCH_DEQ_T16_I8(SQ_Q2_0,    18);  break;
        case SQ_Q2_K:    LAUNCH_DEQ_T16_I8(SQ_Q2_K,    84);  break;
        case SQ_Q3_K:    LAUNCH_DEQ_T16_I8(SQ_Q3_K,    110); break;
        case SQ_Q4_K:    LAUNCH_DEQ_T16_I8(SQ_Q4_K,    144); break;
        case SQ_IQ2_XXS: LAUNCH_DEQ_T16_I8(SQ_IQ2_XXS, 66);  break;
        case SQ_IQ2_XS:  LAUNCH_DEQ_T16_I8(SQ_IQ2_XS,  74);  break;
        case SQ_IQ2_S:   LAUNCH_DEQ_T16_I8(SQ_IQ2_S,   82);  break;
        case SQ_IQ3_XXS: LAUNCH_DEQ_T16_I8(SQ_IQ3_XXS, 98);  break;
        case SQ_IQ3_S:   LAUNCH_DEQ_T16_I8(SQ_IQ3_S,   110); break;
        case SQ_IQ4_XS:  LAUNCH_DEQ_T16_I8(SQ_IQ4_XS,  136); break;
        case SQ_IQ1_S:   LAUNCH_DEQ_T16_I8(SQ_IQ1_S,   50);  break;
        case SQ_IQ1_M:   LAUNCH_DEQ_T16_I8(SQ_IQ1_M,   56);  break;
        case SQ_RP2_IQ1:    LAUNCH_DEQ_T16_I8(SQ_RP2_IQ1,    100); break;
        case SQ_RP4_IQ2S:   LAUNCH_DEQ_T16_I8(SQ_RP4_IQ2S,   138); break;
        case SQ_RP4_IQ3S:   LAUNCH_DEQ_T16_I8(SQ_RP4_IQ3S,   134); break;
        case SQ_RP4_IQ3XXS: LAUNCH_DEQ_T16_I8(SQ_RP4_IQ3XXS, 134); break;
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
#undef LAUNCH_DEQ_T16_I8

    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"

// ============================================================================
// 5. RDNA4 IU8 WMMA Verify-16 Kernel (1..16 tokens, Tile16 weights, Split-K)
//    Feeds raw integer quant codes directly into 8-cycle v_wmma_i32_16x16x16_iu8
//    without per-weight int->float->fp16 conversion.
// ============================================================================

typedef int8_t  i8x8_t  __attribute__((ext_vector_type(8)));
typedef int32_t i32x8_t __attribute__((ext_vector_type(8)));

// clang 23+ no longer converts int8 vectors to the int2 operands of this builtin.
typedef int32_t wmma_i32x2_t __attribute__((ext_vector_type(2)));
#define WMMA_IU8(sa, a, sb, b, acc)                               \
    __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(             \
        sa, __builtin_bit_cast(wmma_i32x2_t, a),                  \
        sb, __builtin_bit_cast(wmma_i32x2_t, b), acc, false)

__device__ __forceinline__ i8x8_t pair_u32_to_i8x8(uint32_t u0, uint32_t u1) {
    uint2 pk = {u0, u1};
    i8x8_t out;
    __builtin_memcpy(&out, &pk, 8);
    return out;
}

__device__ __forceinline__ i8x8_t pack_i8x8(
    int8_t a0, int8_t a1, int8_t a2, int8_t a3,
    int8_t a4, int8_t a5, int8_t a6, int8_t a7
) {
    i8x8_t out = {a0, a1, a2, a3, a4, a5, a6, a7};
    return out;
}

template <bool kSignedW>
__device__ __forceinline__ i32x8_t wmma_i8_step(
    const int8_t* s_x_row,
    int           u,
    int           h,
    i8x8_t        w8,
    i32x8_t       iacc
) {
    const i8x8_t xf = *reinterpret_cast<const i8x8_t*>(s_x_row + u * 16 + h * 8);
#if defined(__gfx1200__) || defined(__gfx1201__)
    return WMMA_IU8(true, xf, kSignedW, w8, iacc);
#else
    (void)xf; (void)w8;
    return iacc;
#endif
}

__device__ __forceinline__ void flush_iacc_scaled(fp32x8_t& dst, i32x8_t iacc, float scale) {
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        dst[e] = fmaf(static_cast<float>(iacc[e]), scale, dst[e]);
    }
}

__global__ __launch_bounds__(256, 4) void quantize_f32_to_i8_blk256_sum16_kernel(
    const float4* __restrict__ src4,
    int8_t* __restrict__       dst_i8,
    float* __restrict__        dst_scales,
    float* __restrict__        dst_sum16,
    int64_t                    n_blocks
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib  = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib >= n_blocks) return;

    const size_t base4 = static_cast<size_t>(ib) * 64 + lane * 2;
    const float4 v0 = src4[base4];
    const float4 v1 = src4[base4 + 1];

    const float s8 = (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w);
    const float s16 = s8 + __shfl_xor(s8, 1);
    if ((lane & 1) == 0) {
        dst_sum16[static_cast<size_t>(ib) * 16 + (lane >> 1)] = s16;
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))
    );
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    const float scale = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    uint2 pk;
    int8_t* p8 = reinterpret_cast<int8_t*>(&pk);
    p8[0] = static_cast<int8_t>(__float2int_rn(v0.x * inv_s));
    p8[1] = static_cast<int8_t>(__float2int_rn(v0.y * inv_s));
    p8[2] = static_cast<int8_t>(__float2int_rn(v0.z * inv_s));
    p8[3] = static_cast<int8_t>(__float2int_rn(v0.w * inv_s));
    p8[4] = static_cast<int8_t>(__float2int_rn(v1.x * inv_s));
    p8[5] = static_cast<int8_t>(__float2int_rn(v1.y * inv_s));
    p8[6] = static_cast<int8_t>(__float2int_rn(v1.z * inv_s));
    p8[7] = static_cast<int8_t>(__float2int_rn(v1.w * inv_s));

    reinterpret_cast<uint2*>(dst_i8)[static_cast<size_t>(ib) * 32 + lane] = pk;
    if (lane == 0) dst_scales[ib] = scale;
}

template <int QT, int BLK_BYTES>
__global__ __launch_bounds__(256, 2) void matmul_quant_wmma16_i8_kernel(
    const int8_t* __restrict__   x_i8,      // [m, k]
    const float* __restrict__    x_scales,  // [m, k/256]
    const float* __restrict__    x_sum16,   // [m, k/16]
    const uint16_t* __restrict__ w_t16,
    float* __restrict__          y_out,     // [nsk, m, n]
    int32_t                      m,
    int32_t                      n,
    int32_t                      k,
    int32_t                      nsk
) {
    constexpr bool kNeedsSign = (QT == SQ_IQ3_XXS || QT == SQ_IQ3_S || QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ2_S);
    constexpr bool kNeedsSum  = (QT == SQ_Q4_K || QT == SQ_Q2_K);

    __shared__ int8_t   s_x[2][16 * 272];
    __shared__ float    s_sx[2][16];
    __shared__ float    s_xsum[2][kNeedsSum ? (16 * 16) : 1];
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == SQ_IQ3_XXS) ? 256 : ((QT == SQ_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == SQ_IQ2_XXS) ? 256 : ((QT == SQ_IQ2_XS) ? 512 : ((QT == SQ_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == SQ_IQ4_XS) ? 16 : 1];

    if constexpr (kNeedsSign) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4T16[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4T16[threadIdx.x];
        }
    }
    if constexpr (QT == SQ_IQ3_XXS) {
        s_u32_lut[threadIdx.x] = iq3xxs_grid[threadIdx.x];
    } else if constexpr (QT == SQ_IQ3_S) {
        s_u32_lut[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_u32_lut[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    } else if constexpr (QT == SQ_IQ2_XXS) {
        s_u64_lut[threadIdx.x] = iq2xxs_grid[threadIdx.x];
    } else if constexpr (QT == SQ_IQ2_XS) {
        s_u64_lut[threadIdx.x] = iq2xs_grid[threadIdx.x];
        s_u64_lut[threadIdx.x + 256] = iq2xs_grid[threadIdx.x + 256];
    } else if constexpr (QT == SQ_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += 256) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == SQ_IQ2_XXS || QT == SQ_IQ2_XS || QT == SQ_IQ3_XXS) {
        if (threadIdx.x < 128) s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == SQ_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }

    const int n_sb256 = k >> 8;
    const int kz = static_cast<int>(blockIdx.z);
    const int sb_start = (kz * n_sb256) / nsk;
    const int sb_end   = ((kz + 1) * n_sb256) / nsk;
    if (sb_start >= sb_end) return;

    auto load_x_sb = [&](int buf, int sb) {
        const int t = threadIdx.x >> 4;
        const int col16 = (threadIdx.x & 15) * 16;
        u32x4_t v = {0, 0, 0, 0};
        if (t < m) {
            v = *reinterpret_cast<const u32x4_t*>(&x_i8[static_cast<size_t>(t) * k + sb * 256 + col16]);
        }
        *reinterpret_cast<u32x4_t*>(&s_x[buf][t * 272 + col16]) = v;
        if (threadIdx.x < 16) {
            s_sx[buf][threadIdx.x] = (threadIdx.x < m)
                ? x_scales[static_cast<size_t>(threadIdx.x) * n_sb256 + sb] : 0.0f;
        }
        if constexpr (kNeedsSum) {
            const int u = threadIdx.x & 15;
            s_xsum[buf][threadIdx.x] = (t < m)
                ? x_sum16[static_cast<size_t>(t) * (n_sb256 * 16) + sb * 16 + u] : 0.0f;
        }
    };

    load_x_sb(0, sb_start);
    LDS_BARRIER();

    const int lane    = threadIdx.x & 31;
    const int c       = lane & 15;
    const int h       = lane >> 4;
    const int wave_id = threadIdx.x >> 5;
    const int tile    = static_cast<int>(blockIdx.x) * 8 + wave_id;
    const int row     = tile * 16 + c;
    const bool valid_tile = (tile * 16 < n);

    constexpr int kSubPer256 = (QT == SQ_Q8_0) ? 8 : ((QT == SQ_Q2_0) ? 4 : 1);
    constexpr size_t kSb256U16 = static_cast<size_t>(kSubPer256) * (BLK_BYTES / 2) * 16;
    const uint16_t* tile_base = w_t16 + static_cast<size_t>(tile) * n_sb256 * kSb256U16;

    fp32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const i32x8_t izero = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int cur_buf = (sb - sb_start) & 1;
        const int nxt_buf = cur_buf ^ 1;

        if (sb + 1 < sb_end) {
            load_x_sb(nxt_buf, sb + 1);
        }

        if (valid_tile) {
            const uint16_t* sb_base = tile_base + static_cast<size_t>(sb) * kSb256U16;
            const int8_t* s_x_row = &s_x[cur_buf][c * 272];
            fp32x8_t facc_sb = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            if constexpr (QT == SQ_Q8_0) {
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint16_t* b = sb_base + static_cast<size_t>(ib32) * (17 * 16);
                    const float d = t16_f16(b, 0, c);
                    i32x8_t iacc = izero;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const int boff = 2 + l * 8;
                        const uint32_t u0 = t16_u32(b, boff + 0, c);
                        const uint32_t u1 = t16_u32(b, boff + 4, c);
                        iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, pair_u32_to_i8x8(u0, u1), iacc);
                    }
                    flush_iacc_scaled(facc_sb, iacc, d);
                }
            } else if constexpr (QT == SQ_Q2_0) {
                #pragma unroll 1
                for (int ib64 = 0; ib64 < 4; ++ib64) {
                    const uint16_t* b = sb_base + static_cast<size_t>(ib64) * (9 * 16);
                    const float d = t16_f16(b, 0, c);
                    i32x8_t iacc = izero;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int sub8 = (q << 1) | h;
                        const uint16_t q16 = t16_u16(b, 2 + sub8 * 2, c);
                        const i8x8_t w8 = pack_i8x8(
                            static_cast<int8_t>(((q16 >>  0) & 3) - 1), static_cast<int8_t>(((q16 >>  2) & 3) - 1),
                            static_cast<int8_t>(((q16 >>  4) & 3) - 1), static_cast<int8_t>(((q16 >>  6) & 3) - 1),
                            static_cast<int8_t>(((q16 >>  8) & 3) - 1), static_cast<int8_t>(((q16 >> 10) & 3) - 1),
                            static_cast<int8_t>(((q16 >> 12) & 3) - 1), static_cast<int8_t>(((q16 >> 14) & 3) - 1)
                        );
                        iacc = wmma_i8_step<true>(s_x_row, ib64 * 4 + q, h, w8, iacc);
                    }
                    flush_iacc_scaled(facc_sb, iacc, d);
                }
            } else if constexpr (QT == SQ_IQ3_S) {
                const float d = t16_f16(sb_base, 0, c);
                const uint32_t sc32 = t16_u32(sb_base, 106, c);
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db = d * static_cast<float>(1 + 2 * ((sc32 >> (4 * ib32)) & 15u));
                    const uint32_t qh = t16_u8(sb_base, 66 + ib32, c);
                    const uint32_t sg32 = t16_u32(sb_base, 74 + 4 * ib32, c);
                    i32x8_t iacc = izero;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const uint8_t sg = static_cast<uint8_t>((sg32 >> (8 * l)) & 0xFFu);
                        const uint16_t qs2 = t16_u16(sb_base, 2 + 8 * ib32 + 2 * l, c);
                        const uint32_t g1 = s_u32_lut[(qs2 & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)];
                        const uint32_t g2 = s_u32_lut[(qs2 >> 8)    | ((qh << (7 - 2 * l)) & 256u)];
                        const i8x8_t w8 = pair_u32_to_i8x8(
                            (g1 ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                            (g2 ^ s_xor[sg >> 4])  + s_add[sg >> 4]
                        );
                        iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, iacc);
                    }
                    flush_iacc_scaled(facc_sb, iacc, db);
                }
            } else if constexpr (QT == SQ_IQ3_XXS) {
                const float d = t16_f16(sb_base, 0, c) * 0.5f;
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint32_t aux32 = t16_u32(sb_base, 66 + 4 * ib32, c);
                    const float db = d * (0.5f + static_cast<float>(aux32 >> 28));
                    i32x8_t iacc = izero;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const uint8_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
                        const uint16_t qs2 = t16_u16(sb_base, 2 + 8 * ib32 + 2 * l, c);
                        const i8x8_t w8 = pair_u32_to_i8x8(
                            (s_u32_lut[qs2 & 0xFFu] ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                            (s_u32_lut[qs2 >> 8]    ^ s_xor[sg >> 4])  + s_add[sg >> 4]
                        );
                        iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, iacc);
                    }
                    flush_iacc_scaled(facc_sb, iacc, db);
                }
            } else if constexpr (QT == SQ_IQ2_S) {
                const float d = t16_f16(sb_base, 0, c) * 0.25f;
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t sc = t16_u8(sb_base, 74 + ib32, c);
                    const uint32_t qh = t16_u8(sb_base, 66 + ib32, c);
                    const uint32_t qs32 = t16_u32(sb_base, 2 + 4 * ib32, c);
                    const uint32_t sg32 = t16_u32(sb_base, 34 + 4 * ib32, c);
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const float dl = d * (0.5f + static_cast<float>(p ? (sc >> 4) : (sc & 15)));
                        const uint32_t gidx = ((qs32 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
                        const uint64_t g64 = s_u64_lut[gidx];
                        const uint8_t sg = static_cast<uint8_t>((sg32 >> (8 * l)) & 0xFFu);
                        const i8x8_t w8 = pair_u32_to_i8x8(
                            (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                            (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]
                        );
                        const i32x8_t iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, izero);
                        flush_iacc_scaled(facc_sb, iacc, dl);
                    }
                }
            } else if constexpr (QT == SQ_IQ2_XS) {
                const float d = t16_f16(sb_base, 0, c) * 0.25f;
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t sc = t16_u8(sb_base, 66 + ib32, c);
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const float db = d * (0.5f + static_cast<float>(p ? (sc >> 4) : (sc & 15)));
                        const uint16_t q = t16_u16(sb_base, 2 + 2 * (ib32 * 4 + l), c);
                        const uint64_t g64 = s_u64_lut[q & 511u];
                        const uint8_t sg = s_ksigns[q >> 9];
                        const i8x8_t w8 = pair_u32_to_i8x8(
                            (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                            (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]
                        );
                        const i32x8_t iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, izero);
                        flush_iacc_scaled(facc_sb, iacc, db);
                    }
                }
            } else if constexpr (QT == SQ_IQ2_XXS) {
                const float d = t16_f16(sb_base, 0, c) * 0.25f;
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint32_t aux0 = t16_u32(sb_base, 2 + 8 * ib32, c);
                    const uint32_t aux1 = t16_u32(sb_base, 6 + 8 * ib32, c);
                    const float db = d * (0.5f + static_cast<float>(aux1 >> 28));
                    i32x8_t iacc = izero;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const uint64_t g64 = s_u64_lut[(aux0 >> (8 * l)) & 0xFFu];
                        const uint8_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
                        const i8x8_t w8 = pair_u32_to_i8x8(
                            (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
                            (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]
                        );
                        iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, iacc);
                    }
                    flush_iacc_scaled(facc_sb, iacc, db);
                }
            } else if constexpr (QT == SQ_IQ1_S) {
                const float d = t16_f16(sb_base, 0, c) * 0.125f;
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint16_t qh = t16_u16(sb_base, 34 + 2 * ib32, c);
                    const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
                    const int dlt = (qh & 0x8000u) ? -1 : 1;
                    const uint32_t qs32 = t16_u32(sb_base, 2 + 4 * ib32, c);
                    i32x8_t iacc = izero;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const uint32_t gidx = ((qs32 >> (8 * l)) & 0xFFu) | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
                        const uint64_t g64 = iq1s_grid[gidx];
                        const i8x8_t w8 = pack_i8x8(
                            static_cast<int8_t>(static_cast<int8_t>((g64 >>  0) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >>  8) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 16) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 24) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 32) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 40) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 48) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 56) & 0xFFu) * 8 + dlt)
                        );
                        iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, iacc);
                    }
                    flush_iacc_scaled(facc_sb, iacc, dl);
                }
            } else if constexpr (QT == SQ_IQ1_M) {
                const uint16_t sc0 = t16_u16(sb_base, 48, c), sc1 = t16_u16(sb_base, 50, c);
                const uint16_t sc2 = t16_u16(sb_base, 52, c), sc3 = t16_u16(sb_base, 54, c);
                const uint16_t s16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                __half dh; __builtin_memcpy(&dh, &s16, 2);
                const float d = __half2float(dh) * 0.125f;
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint16_t scv = t16_u16(sb_base, 48 + 2 * (ib32 >> 1), c);
                    const uint32_t qs32 = t16_u32(sb_base, 4 * ib32, c);
                    const uint16_t qh16 = t16_u16(sb_base, 32 + 2 * ib32, c);
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const int sh = 6 * (ib32 & 1) + (p ? 3 : 0);
                        const float dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
                        const uint8_t qh_n = static_cast<uint8_t>((qh16 >> (4 * l)) & 0xFu);
                        const uint32_t gidx = ((qs32 >> (8 * l)) & 0xFFu) | (static_cast<uint32_t>(qh_n & 7) << 8);
                        const int dlt = (qh_n & 8) ? -1 : 1;
                        const uint64_t g64 = iq1s_grid[gidx];
                        const i8x8_t w8 = pack_i8x8(
                            static_cast<int8_t>(static_cast<int8_t>((g64 >>  0) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >>  8) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 16) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 24) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 32) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 40) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 48) & 0xFFu) * 8 + dlt),
                            static_cast<int8_t>(static_cast<int8_t>((g64 >> 56) & 0xFFu) * 8 + dlt)
                        );
                        const i32x8_t iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, izero);
                        flush_iacc_scaled(facc_sb, iacc, dl);
                    }
                }
            } else if constexpr (QT == SQ_RP2_IQ1) {
                const uint32_t dbits = t16_u32(sb_base, 96, c);
                #pragma unroll 1
                for (int u = 0; u < 16; ++u) {
                    const int chunk8 = u * 2 + h;
                    const uint16_t q16 = t16_u16(sb_base, chunk8 * 2, c);
                    const float dl = t16_f16(sb_base, 64 + u * 2, c) * 0.125f;
                    const int dm = ((dbits >> chunk8) & 1u) ? -9 : -7;
                    const i8x8_t w8 = pack_i8x8(
                        static_cast<int8_t>(static_cast<int>((q16 >>  0) & 3u) * 8 + dm),
                        static_cast<int8_t>(static_cast<int>((q16 >>  2) & 3u) * 8 + dm),
                        static_cast<int8_t>(static_cast<int>((q16 >>  4) & 3u) * 8 + dm),
                        static_cast<int8_t>(static_cast<int>((q16 >>  6) & 3u) * 8 + dm),
                        static_cast<int8_t>(static_cast<int>((q16 >>  8) & 3u) * 8 + dm),
                        static_cast<int8_t>(static_cast<int>((q16 >> 10) & 3u) * 8 + dm),
                        static_cast<int8_t>(static_cast<int>((q16 >> 12) & 3u) * 8 + dm),
                        static_cast<int8_t>(static_cast<int>((q16 >> 14) & 3u) * 8 + dm)
                    );
                    const i32x8_t iacc = wmma_i8_step<true>(s_x_row, u, h, w8, izero);
                    flush_iacc_scaled(facc_sb, iacc, dl);
                }
            } else if constexpr (QT == SQ_RP4_IQ2S) {
                const float d = t16_f16(sb_base, 0, c) * 0.25f;
                #pragma unroll 1
                for (int u = 0; u < 16; ++u) {
                    const int ib32 = u >> 1;
                    const int p    = u & 1;
                    const uint8_t sc = t16_u8(sb_base, 2 + ib32, c);
                    const float dl = d * (0.5f + static_cast<float>(p ? (sc >> 4) : (sc & 15)));
                    const uint32_t q32 = t16_u32(sb_base, 10 + (u * 2 + h) * 4, c);
                    uint32_t lo4, hi4;
                    r4_decode_iq2_pair(q32, lo4, hi4);
                    const i8x8_t w8 = pair_u32_to_i8x8(lo4, hi4);
                    flush_iacc_scaled(facc_sb, wmma_i8_step<true>(s_x_row, u, h, w8, izero), dl);
                }
            } else if constexpr (QT == SQ_RP4_IQ3S) {
                const float d = t16_f16(sb_base, 0, c);
                const uint32_t sc32 = t16_u32(sb_base, 2, c);
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db_s = d * static_cast<float>(1 + 2 * ((sc32 >> (4 * ib32)) & 15u));
                    i32x8_t iacc = izero;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const uint32_t q32 = t16_u32(sb_base, 6 + (ib32 * 4 + l) * 4, c);
                        uint32_t lo4, hi4;
                        r4_decode_iq3s_pair(q32, lo4, hi4);
                        const i8x8_t w8 = pair_u32_to_i8x8(lo4, hi4);
                        iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, iacc);
                    }
                    flush_iacc_scaled(facc_sb, iacc, db_s);
                }
            } else if constexpr (QT == SQ_RP4_IQ3XXS) {
                const float d = t16_f16(sb_base, 0, c) * 0.5f;
                const uint32_t sc32 = t16_u32(sb_base, 2, c);
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db_s = d * (0.5f + static_cast<float>((sc32 >> (4 * ib32)) & 15u));
                    i32x8_t iacc = izero;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = (p << 1) | h;
                        const uint32_t q32 = t16_u32(sb_base, 6 + (ib32 * 4 + l) * 4, c);
                        uint32_t lo4, hi4;
                        r4_decode_iq3xxs_pair(q32, lo4, hi4);
                        const i8x8_t w8 = pair_u32_to_i8x8(lo4, hi4);
                        iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + p, h, w8, iacc);
                    }
                    flush_iacc_scaled(facc_sb, iacc, db_s);
                }
            } else if constexpr (QT == SQ_IQ4_XS) {
                const float d = t16_f16(sb_base, 0, c);
                const uint16_t sh = t16_u16(sb_base, 2, c);
                const uint32_t sl32 = t16_u32(sb_base, 4, c);
                #pragma unroll 1
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const int ls = static_cast<int>(((sl32 >> (4 * ib32)) & 15u) | (((sh >> (2 * ib32)) & 3u) << 4));
                    const float dl = d * static_cast<float>(ls - 32);
                    const int boff = 8 + 16 * ib32 + 8 * h;
                    const uint16_t w0 = t16_u16(sb_base, boff + 0, c);
                    const uint16_t w1 = t16_u16(sb_base, boff + 2, c);
                    const uint16_t w2 = t16_u16(sb_base, boff + 4, c);
                    const uint16_t w3 = t16_u16(sb_base, boff + 6, c);
                    const i8x8_t lo = pack_i8x8(
                        s_iq4nl[(w0 & 0x0Fu)], s_iq4nl[((w0 >> 8) & 0x0Fu)],
                        s_iq4nl[(w1 & 0x0Fu)], s_iq4nl[((w1 >> 8) & 0x0Fu)],
                        s_iq4nl[(w2 & 0x0Fu)], s_iq4nl[((w2 >> 8) & 0x0Fu)],
                        s_iq4nl[(w3 & 0x0Fu)], s_iq4nl[((w3 >> 8) & 0x0Fu)]
                    );
                    const i8x8_t hi = pack_i8x8(
                        s_iq4nl[((w0 >> 4) & 0x0Fu)], s_iq4nl[((w0 >> 12) & 0x0Fu)],
                        s_iq4nl[((w1 >> 4) & 0x0Fu)], s_iq4nl[((w1 >> 12) & 0x0Fu)],
                        s_iq4nl[((w2 >> 4) & 0x0Fu)], s_iq4nl[((w2 >> 12) & 0x0Fu)],
                        s_iq4nl[((w3 >> 4) & 0x0Fu)], s_iq4nl[((w3 >> 12) & 0x0Fu)]
                    );
                    i32x8_t iacc = wmma_i8_step<true>(s_x_row, ib32 * 2 + 0, h, lo, izero);
                    iacc         = wmma_i8_step<true>(s_x_row, ib32 * 2 + 1, h, hi, iacc);
                    flush_iacc_scaled(facc_sb, iacc, dl);
                }
            } else if constexpr (QT == SQ_Q4_K) {
                const float d = t16_f16(sb_base, 0, c);
                const float mn = t16_f16(sb_base, 2, c);
                const uint32_t sc0 = t16_u32(sb_base, 4, c);
                const uint32_t sc1 = t16_u32(sb_base, 8, c);
                const uint32_t sc2 = t16_u32(sb_base, 12, c);
                #pragma unroll 1
                for (int j64 = 0; j64 < 4; ++j64) {
                    uint8_t s0, m0, s1, m1;
                    const int j0 = 2 * j64, j1 = j0 + 1;
                    if (j0 < 4) {
                        s0 = (sc0 >> (8 * j0)) & 63u; m0 = (sc1 >> (8 * j0)) & 63u;
                        s1 = (sc0 >> (8 * j1)) & 63u; m1 = (sc1 >> (8 * j1)) & 63u;
                    } else {
                        const int k0 = j0 - 4, k1 = j1 - 4;
                        const uint8_t b0 = (sc2 >> (8 * k0)) & 0xFFu;
                        const uint8_t b1 = (sc2 >> (8 * k1)) & 0xFFu;
                        s0 = (b0 & 0x0Fu) | ((((sc0 >> (8 * k0)) >> 6) & 3u) << 4);
                        m0 = (b0 >> 4)    | ((((sc1 >> (8 * k0)) >> 6) & 3u) << 4);
                        s1 = (b1 & 0x0Fu) | ((((sc0 >> (8 * k1)) >> 6) & 3u) << 4);
                        m1 = (b1 >> 4)    | ((((sc1 >> (8 * k1)) >> 6) & 3u) << 4);
                    }
                    const float dl0 = d * static_cast<float>(s0), ml0 = mn * static_cast<float>(m0);
                    const float dl1 = d * static_cast<float>(s1), ml1 = mn * static_cast<float>(m1);
                    const int boff0 = 16 + 32 * j64 + 8 * h;
                    const int boff1 = boff0 + 16;
                    const uint16_t a0 = t16_u16(sb_base, boff0 + 0, c), a1 = t16_u16(sb_base, boff0 + 2, c);
                    const uint16_t a2 = t16_u16(sb_base, boff0 + 4, c), a3 = t16_u16(sb_base, boff0 + 6, c);
                    const uint16_t b0 = t16_u16(sb_base, boff1 + 0, c), b1 = t16_u16(sb_base, boff1 + 2, c);
                    const uint16_t b2 = t16_u16(sb_base, boff1 + 4, c), b3 = t16_u16(sb_base, boff1 + 6, c);

                    const i8x8_t q0 = pack_i8x8(a0 & 15u, (a0 >> 8) & 15u, a1 & 15u, (a1 >> 8) & 15u, a2 & 15u, (a2 >> 8) & 15u, a3 & 15u, (a3 >> 8) & 15u);
                    const i8x8_t q1 = pack_i8x8(b0 & 15u, (b0 >> 8) & 15u, b1 & 15u, (b1 >> 8) & 15u, b2 & 15u, (b2 >> 8) & 15u, b3 & 15u, (b3 >> 8) & 15u);
                    i32x8_t iacc0 = wmma_i8_step<false>(s_x_row, j64 * 4 + 0, h, q0, izero);
                    iacc0         = wmma_i8_step<false>(s_x_row, j64 * 4 + 1, h, q1, iacc0);
                    flush_iacc_scaled(facc_sb, iacc0, dl0);

                    const i8x8_t q2 = pack_i8x8((a0 >> 4) & 15u, a0 >> 12, (a1 >> 4) & 15u, a1 >> 12, (a2 >> 4) & 15u, a2 >> 12, (a3 >> 4) & 15u, a3 >> 12);
                    const i8x8_t q3 = pack_i8x8((b0 >> 4) & 15u, b0 >> 12, (b1 >> 4) & 15u, b1 >> 12, (b2 >> 4) & 15u, b2 >> 12, (b3 >> 4) & 15u, b3 >> 12);
                    i32x8_t iacc1 = wmma_i8_step<false>(s_x_row, j64 * 4 + 2, h, q2, izero);
                    iacc1         = wmma_i8_step<false>(s_x_row, j64 * 4 + 3, h, q3, iacc1);
                    flush_iacc_scaled(facc_sb, iacc1, dl1);

                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int tb = (h * 8 + e) * 16 + j64 * 4;
                        acc[e] = fmaf(-ml0, s_xsum[cur_buf][tb + 0] + s_xsum[cur_buf][tb + 1], acc[e]);
                        acc[e] = fmaf(-ml1, s_xsum[cur_buf][tb + 2] + s_xsum[cur_buf][tb + 3], acc[e]);
                    }
                }
            } else if constexpr (QT == SQ_Q2_K) {
                const float d = t16_f16(sb_base, 80, c);
                const float mn = t16_f16(sb_base, 82, c);
                #pragma unroll 1
                for (int n128 = 0; n128 < 2; ++n128) {
                    const uint32_t sc_lo = t16_u32(sb_base, n128 * 8 + 0, c);
                    const uint32_t sc_hi = t16_u32(sb_base, n128 * 8 + 4, c);
                    const int boff0 = 16 + n128 * 32 + 8 * h;
                    const int boff1 = boff0 + 16;
                    const uint16_t a0 = t16_u16(sb_base, boff0 + 0, c), a1 = t16_u16(sb_base, boff0 + 2, c);
                    const uint16_t a2 = t16_u16(sb_base, boff0 + 4, c), a3 = t16_u16(sb_base, boff0 + 6, c);
                    const uint16_t b0 = t16_u16(sb_base, boff1 + 0, c), b1 = t16_u16(sb_base, boff1 + 2, c);
                    const uint16_t b2 = t16_u16(sb_base, boff1 + 4, c), b3 = t16_u16(sb_base, boff1 + 6, c);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t scw = (j < 2) ? (sc_lo >> (16 * j)) : (sc_hi >> (16 * (j - 2)));
                        const uint8_t s0 = scw & 0xFFu, s1 = (scw >> 8) & 0xFFu;
                        const float dl0 = d * static_cast<float>(s0 & 15u), ml0 = mn * static_cast<float>(s0 >> 4);
                        const float dl1 = d * static_cast<float>(s1 & 15u), ml1 = mn * static_cast<float>(s1 >> 4);
                        const int sh = 2 * j;
                        const int u0 = n128 * 8 + j * 2 + 0;
                        const int u1 = n128 * 8 + j * 2 + 1;
                        const i8x8_t q0 = pack_i8x8((a0 >> sh) & 3u, (a0 >> (8 + sh)) & 3u, (a1 >> sh) & 3u, (a1 >> (8 + sh)) & 3u, (a2 >> sh) & 3u, (a2 >> (8 + sh)) & 3u, (a3 >> sh) & 3u, (a3 >> (8 + sh)) & 3u);
                        const i8x8_t q1 = pack_i8x8((b0 >> sh) & 3u, (b0 >> (8 + sh)) & 3u, (b1 >> sh) & 3u, (b1 >> (8 + sh)) & 3u, (b2 >> sh) & 3u, (b2 >> (8 + sh)) & 3u, (b3 >> sh) & 3u, (b3 >> (8 + sh)) & 3u);
                        flush_iacc_scaled(facc_sb, wmma_i8_step<false>(s_x_row, u0, h, q0, izero), dl0);
                        flush_iacc_scaled(facc_sb, wmma_i8_step<false>(s_x_row, u1, h, q1, izero), dl1);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int tb = (h * 8 + e) * 16;
                            acc[e] = fmaf(-ml0, s_xsum[cur_buf][tb + u0], acc[e]);
                            acc[e] = fmaf(-ml1, s_xsum[cur_buf][tb + u1], acc[e]);
                        }
                    }
                }
            } else if constexpr (QT == SQ_Q3_K) {
                const float d = t16_f16(sb_base, 108, c);
                const uint32_t s_lo0 = t16_u32(sb_base, 96, c);
                const uint32_t s_lo1 = t16_u32(sb_base, 100, c);
                const uint32_t s_hi  = t16_u32(sb_base, 104, c);
                const int hoff0 = 8 * h, hoff1 = hoff0 + 16;
                const uint16_t ha0 = t16_u16(sb_base, hoff0 + 0, c), ha1 = t16_u16(sb_base, hoff0 + 2, c);
                const uint16_t ha2 = t16_u16(sb_base, hoff0 + 4, c), ha3 = t16_u16(sb_base, hoff0 + 6, c);
                const uint16_t hb0 = t16_u16(sb_base, hoff1 + 0, c), hb1 = t16_u16(sb_base, hoff1 + 2, c);
                const uint16_t hb2 = t16_u16(sb_base, hoff1 + 4, c), hb3 = t16_u16(sb_base, hoff1 + 6, c);
                auto get_sc = [&](int is) -> float {
                    const uint32_t lo_w = ((is & 7) < 4) ? s_lo0 : s_lo1;
                    const int bshift = 8 * (is & 3) + ((is >= 8) ? 4 : 0);
                    const uint32_t sc_lo = (lo_w >> bshift) & 0x0Fu;
                    const uint32_t sc_hi = (s_hi >> (8 * (is & 3) + 2 * (is >> 2))) & 0x03u;
                    return d * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
                };
                #pragma unroll 1
                for (int n128 = 0; n128 < 2; ++n128) {
                    const int qoff0 = 32 + n128 * 32 + 8 * h, qoff1 = qoff0 + 16;
                    const uint16_t qa0 = t16_u16(sb_base, qoff0 + 0, c), qa1 = t16_u16(sb_base, qoff0 + 2, c);
                    const uint16_t qa2 = t16_u16(sb_base, qoff0 + 4, c), qa3 = t16_u16(sb_base, qoff0 + 6, c);
                    const uint16_t qb0 = t16_u16(sb_base, qoff1 + 0, c), qb1 = t16_u16(sb_base, qoff1 + 2, c);
                    const uint16_t qb2 = t16_u16(sb_base, qoff1 + 4, c), qb3 = t16_u16(sb_base, qoff1 + 6, c);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float dl0 = get_sc(n128 * 8 + j * 2 + 0);
                        const float dl1 = get_sc(n128 * 8 + j * 2 + 1);
                        const int sh = 2 * j;
                        const uint8_t m_bit = static_cast<uint8_t>(1u << (n128 * 4 + j));
                        auto q3i = [&](uint8_t qb, uint8_t hb) -> int8_t {
                            return static_cast<int8_t>(static_cast<int>((qb >> sh) & 3) - ((hb & m_bit) ? 0 : 4));
                        };
                        const i8x8_t w0 = pack_i8x8(
                            q3i(qa0 & 0xFFu, ha0 & 0xFFu), q3i(qa0 >> 8, ha0 >> 8),
                            q3i(qa1 & 0xFFu, ha1 & 0xFFu), q3i(qa1 >> 8, ha1 >> 8),
                            q3i(qa2 & 0xFFu, ha2 & 0xFFu), q3i(qa2 >> 8, ha2 >> 8),
                            q3i(qa3 & 0xFFu, ha3 & 0xFFu), q3i(qa3 >> 8, ha3 >> 8)
                        );
                        const i8x8_t w1 = pack_i8x8(
                            q3i(qb0 & 0xFFu, hb0 & 0xFFu), q3i(qb0 >> 8, hb0 >> 8),
                            q3i(qb1 & 0xFFu, hb1 & 0xFFu), q3i(qb1 >> 8, hb1 >> 8),
                            q3i(qb2 & 0xFFu, hb2 & 0xFFu), q3i(qb2 >> 8, hb2 >> 8),
                            q3i(qb3 & 0xFFu, hb3 & 0xFFu), q3i(qb3 >> 8, hb3 >> 8)
                        );
                        flush_iacc_scaled(facc_sb, wmma_i8_step<true>(s_x_row, n128 * 8 + j * 2 + 0, h, w0, izero), dl0);
                        flush_iacc_scaled(facc_sb, wmma_i8_step<true>(s_x_row, n128 * 8 + j * 2 + 1, h, w1, izero), dl1);
                    }
                }
            }

            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[e] = fmaf(facc_sb[e], s_sx[cur_buf][h * 8 + e], acc[e]);
            }
        }

        if (sb + 1 < sb_end) {
            LDS_BARRIER();
        }
    }

    if (row < n) {
        float* y_base = y_out + static_cast<size_t>(kz) * m * n;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = h * 8 + e;
            if (t < m) {
                y_base[static_cast<size_t>(t) * n + row] = acc[e];
            }
        }
    }
}

extern "C" {

int32_t my_hip_quantize_f32_to_i8_blk256_sum16(
    const float* src,
    int8_t*      dst_i8,
    float*       dst_scales,
    float*       dst_sum16,
    int64_t      n_elems,
    void*        stream
) {
    if (n_elems <= 0 || (n_elems & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int64_t n_blocks = n_elems >> 8;
    hipLaunchKernelGGL(
        quantize_f32_to_i8_blk256_sum16_kernel,
        dim3(static_cast<unsigned int>((n_blocks + 7) / 8)), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(src), dst_i8, dst_scales, dst_sum16, n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_quant_wmma16_i8(
    const int8_t*  x_i8,
    const float*   x_scales,
    const float*   x_sum16,
    const uint8_t* w_t16,
    float*         y,
    float*         splitk_scratch,
    int32_t        quant_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
) {
    if (m <= 0 || m > 16 || n <= 0 || (n & 15) != 0 || k <= 0 || (k & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int n_sb256 = k >> 8;
    const int n_wg_x  = ((n >> 4) + 7) >> 3;
    int nsk = 1;
    if (splitk_scratch != nullptr && n_wg_x < 112 && n_sb256 >= 4) {
        const int max_nsk_buf = static_cast<int>((8 * 16 * 8192) / (static_cast<int64_t>(m) * n));
        const int max_nsk = (max_nsk_buf < n_sb256) ? max_nsk_buf : n_sb256;
        nsk = (112 + n_wg_x - 1) / n_wg_x;
        if (nsk > max_nsk) nsk = max_nsk;
        if (nsk < 1) nsk = 1;
    }
    float* y_dst = (nsk > 1) ? splitk_scratch : y;
    const dim3 block(256);
    const dim3 grid(n_wg_x, 1, nsk);
    hipStream_t st = static_cast<hipStream_t>(stream);

#define LAUNCH_WMMA16_I8(QT, BB) \
    hipLaunchKernelGGL( \
        (matmul_quant_wmma16_i8_kernel<QT, BB>), \
        grid, block, 0, st, \
        x_i8, x_scales, x_sum16, \
        reinterpret_cast<const uint16_t*>(w_t16), \
        y_dst, m, n, k, nsk \
    )

    switch (quant_type) {
        case SQ_Q8_0:    LAUNCH_WMMA16_I8(SQ_Q8_0,    34);  break;
        case SQ_Q2_0:    LAUNCH_WMMA16_I8(SQ_Q2_0,    18);  break;
        case SQ_Q2_K:    LAUNCH_WMMA16_I8(SQ_Q2_K,    84);  break;
        case SQ_Q3_K:    LAUNCH_WMMA16_I8(SQ_Q3_K,    110); break;
        case SQ_Q4_K:    LAUNCH_WMMA16_I8(SQ_Q4_K,    144); break;
        case SQ_IQ2_XXS: LAUNCH_WMMA16_I8(SQ_IQ2_XXS, 66);  break;
        case SQ_IQ2_XS:  LAUNCH_WMMA16_I8(SQ_IQ2_XS,  74);  break;
        case SQ_IQ2_S:   LAUNCH_WMMA16_I8(SQ_IQ2_S,   82);  break;
        case SQ_IQ3_XXS: LAUNCH_WMMA16_I8(SQ_IQ3_XXS, 98);  break;
        case SQ_IQ3_S:   LAUNCH_WMMA16_I8(SQ_IQ3_S,   110); break;
        case SQ_IQ4_XS:  LAUNCH_WMMA16_I8(SQ_IQ4_XS,  136); break;
        case SQ_IQ1_S:   LAUNCH_WMMA16_I8(SQ_IQ1_S,   50);  break;
        case SQ_IQ1_M:   LAUNCH_WMMA16_I8(SQ_IQ1_M,   56);  break;
        case SQ_RP2_IQ1:    LAUNCH_WMMA16_I8(SQ_RP2_IQ1,    100); break;
        case SQ_RP4_IQ2S:   LAUNCH_WMMA16_I8(SQ_RP4_IQ2S,   138); break;
        case SQ_RP4_IQ3S:   LAUNCH_WMMA16_I8(SQ_RP4_IQ3S,   134); break;
        case SQ_RP4_IQ3XXS: LAUNCH_WMMA16_I8(SQ_RP4_IQ3XXS, 134); break;
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
#undef LAUNCH_WMMA16_I8

    hipError_t err = hipGetLastError();
    if (err == hipSuccess && nsk > 1) {
        const int64_t total = static_cast<int64_t>(m) * n;
        hipLaunchKernelGGL(
            sum_splitk_partials_f32_kernel,
            dim3(static_cast<unsigned int>((total + 255) / 256)),
            dim3(256),
            0, st,
            splitk_scratch, y, nsk, total
        );
        err = hipGetLastError();
    }
    return static_cast<int32_t>(err);
}

} // extern "C"
