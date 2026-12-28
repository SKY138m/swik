// Quantized block dequantization & F32-accumulation matrix multiplication kernels
// for Glimmer 1.5 (all 13 GGML quantization types in GSQ-RCO GGUF).
//
// Supported GGML types:
//   - Q8_0 (8), Q2_0 (42)
//   - Q2_K (10), Q3_K (11), Q4_K (12)
//   - IQ1_S (19), IQ1_M (29)
//   - IQ2_XXS (16), IQ2_XS (17), IQ2_S (22)
//   - IQ3_XXS (18), IQ3_S (21), IQ4_XS (23)
//
// Design:
//   A single templated `dequant_block(type, blk_ptr, emit)` implements each
//   format once and powers both:
//     1. `my_hip_dequantize_row_f32`: exact block-by-block dequantization
//        (unit-tested 1:1 against llama.cpp's `dequantize_row_*`).
//     2. `my_hip_matmul_quant_f32`: on-the-fly dequant + F32 dot product
//        (zero 256-float local array spill; exact F32 activations).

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

enum GgmlQuantType : int32_t {
    QT_Q8_0    = 8,
    QT_Q2_K    = 10,
    QT_Q3_K    = 11,
    QT_Q4_K    = 12,
    QT_IQ2_XXS = 16,
    QT_IQ2_XS  = 17,
    QT_IQ3_XXS = 18,
    QT_IQ1_S   = 19,
    QT_IQ3_S   = 21,
    QT_IQ2_S   = 22,
    QT_IQ4_XS  = 23,
    QT_IQ1_M   = 29,
    QT_Q2_0    = 42,
    QT_RP2_IQ1   = 50, // Lossless 2-bit zero-LUT repack of IQ1_S / IQ1_M (100 B/256)
    QT_RP3_Q3K   = 51, // Lossless 3-bit zero-LUT repack of Q3_K (116 B/256)
    QT_RP3_IQ2   = 52, // Lossless 3-bit zero-LUT repack of IQ2_XXS / IQ2_XS / IQ2_S (116 B/256)
    QT_RP4_IQ2S  = 53, // Lossless 4-bit zero-LUT repack of IQ2_S (138 B/256, +56 B/256)
    QT_RP4_IQ3S  = 54, // Lossless 4-bit zero-LUT repack of IQ3_S (134 B/256, +24 B/256)
    QT_RP4_IQ3XXS = 55, // Lossless 4-bit zero-LUT repack of IQ3_XXS (134 B/256, +36 B/256)
};

__host__ __device__ __forceinline__ int quant_block_elems(int32_t t) {
    if (t == QT_Q8_0) return 32;
    if (t == QT_Q2_0) return 64;
    return 256;
}

__host__ __device__ __forceinline__ int quant_block_bytes(int32_t t) {
    switch (t) {
        case QT_Q8_0:    return 34;
        case QT_Q2_0:    return 18;
        case QT_Q2_K:    return 84;
        case QT_Q3_K:    return 110;
        case QT_Q4_K:    return 144;
        case QT_IQ2_XXS: return 66;
        case QT_IQ2_XS:  return 74;
        case QT_IQ2_S:   return 82;
        case QT_IQ3_XXS: return 98;
        case QT_IQ3_S:   return 110;
        case QT_IQ4_XS:  return 136;
        case QT_IQ1_S:   return 50;
        case QT_IQ1_M:   return 56;
        case QT_RP2_IQ1:    return 100;
        case QT_RP3_Q3K:    return 116;
        case QT_RP3_IQ2:    return 116;
        case QT_RP4_IQ2S:   return 138;
        case QT_RP4_IQ3S:   return 134;
        case QT_RP4_IQ3XXS: return 134;
        default:            return 0;
    }
}

__device__ __forceinline__ uint16_t rd_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t rd_u32(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ uint64_t rd_u64(const uint8_t* p) {
    uint64_t v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

__device__ __forceinline__ float rd_f16(const uint8_t* p) {
    const uint16_t bits = rd_u16(p);
    __half h;
    __builtin_memcpy(&h, &bits, 2);
    return __half2float(h);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <typename Emit>
__device__ __forceinline__ void dequant_block_emit(int32_t t, const uint8_t* b, Emit emit) {
    switch (t) {
        case QT_Q8_0: {
            const float d = rd_f16(b);
            const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
            for (int j = 0; j < 32; ++j) {
                emit(j, static_cast<float>(qs[j]) * d);
            }
            return;
        }
        case QT_Q2_0: {
            const float d = rd_f16(b);
            for (int j = 0; j < 64; ++j) {
                const int q = (b[2 + (j >> 2)] >> ((j & 3) * 2)) & 3;
                emit(j, static_cast<float>(q - 1) * d);
            }
            return;
        }
        case QT_Q2_K: {
            const float d  = rd_f16(b + 80);
            const float mn = rd_f16(b + 82);
            const uint8_t* q = b + 16;
            int is = 0;
            int out_idx = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = b[is++];
                    float dl = d * static_cast<float>(sc & 0xF);
                    float ml = mn * static_cast<float>(sc >> 4);
                    for (int l = 0; l < 16; ++l) {
                        emit(out_idx++, dl * static_cast<float>((q[l] >> shift) & 3) - ml);
                    }
                    sc = b[is++];
                    dl = d * static_cast<float>(sc & 0xF);
                    ml = mn * static_cast<float>(sc >> 4);
                    for (int l = 0; l < 16; ++l) {
                        emit(out_idx++, dl * static_cast<float>((q[l + 16] >> shift) & 3) - ml);
                    }
                    shift += 2;
                }
                q += 32;
            }
            return;
        }
        case QT_Q3_K: {
            const uint8_t* hm = b;
            const uint8_t* q  = b + 32;
            const float d_all = rd_f16(b + 108);
            const uint32_t kmask1 = 0x03030303u;
            const uint32_t kmask2 = 0x0f0f0f0fu;
            uint32_t aux[4];
            aux[0] = rd_u32(b + 96);
            aux[1] = rd_u32(b + 100);
            aux[2] = rd_u32(b + 104);
            aux[3] = 0;
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

            int is = 0;
            int out_idx = 0;
            uint8_t m = 1;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int8_t v = static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                        emit(out_idx++, dl * static_cast<float>(v));
                    }
                    dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int8_t v = static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                        emit(out_idx++, dl * static_cast<float>(v));
                    }
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
            return;
        }
        case QT_Q4_K: {
            const float d  = rd_f16(b);
            const float mn = rd_f16(b + 2);
            const uint8_t* sc = b + 4;
            const uint8_t* q  = b + 16;
            int is = 0;
            int out_idx = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s, m;
                get_scale_min_k4(is, sc, s, m);
                const float d1 = d * static_cast<float>(s);
                const float m1 = mn * static_cast<float>(m);
                get_scale_min_k4(is + 1, sc, s, m);
                const float d2 = d * static_cast<float>(s);
                const float m2 = mn * static_cast<float>(m);
                for (int l = 0; l < 32; ++l) {
                    emit(out_idx++, d1 * static_cast<float>(q[l] & 15) - m1);
                }
                for (int l = 0; l < 32; ++l) {
                    emit(out_idx++, d2 * static_cast<float>(q[l] >> 4) - m2);
                }
                q += 32;
                is += 2;
            }
            return;
        }
        case QT_IQ1_S: {
            const float d = rd_f16(b);
            const uint8_t* qs = b + 2;
            int out_idx = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = rd_u16(b + 34 + 2 * ib);
                const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = static_cast<uint32_t>(qs[l]) | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
                    const uint64_t g64 = iq1s_grid[gidx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
                        emit(out_idx++, dl * (static_cast<float>(gv) + delta));
                    }
                }
                qs += 4;
            }
            return;
        }
        case QT_IQ1_M: {
            const uint8_t* qs = b;
            const uint8_t* qh = b + 32;
            const uint16_t sc0 = rd_u16(b + 48);
            const uint16_t sc1 = rd_u16(b + 50);
            const uint16_t sc2 = rd_u16(b + 52);
            const uint16_t sc3 = rd_u16(b + 54);
            const uint16_t sc_arr[4] = {sc0, sc1, sc2, sc3};
            const uint16_t s16 = static_cast<uint16_t>(
                (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u)
            );
            __half dh;
            __builtin_memcpy(&dh, &s16, 2);
            const float d = __half2float(dh);

            int out_idx = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t scv = sc_arr[ib >> 1];
                const int sh = 6 * (ib & 1);
                const float dl1 = d * static_cast<float>(2 * ((scv >> (sh + 0)) & 7) + 1);
                const float dl2 = d * static_cast<float>(2 * ((scv >> (sh + 3)) & 7) + 1);
                uint16_t idx[4];
                idx[0] = static_cast<uint16_t>(qs[0]) | (static_cast<uint16_t>(qh[0] & 0x07u) << 8);
                idx[1] = static_cast<uint16_t>(qs[1]) | (static_cast<uint16_t>((qh[0] >> 4) & 0x07u) << 8);
                idx[2] = static_cast<uint16_t>(qs[2]) | (static_cast<uint16_t>(qh[1] & 0x07u) << 8);
                idx[3] = static_cast<uint16_t>(qs[3]) | (static_cast<uint16_t>((qh[1] >> 4) & 0x07u) << 8);
                const float delta[4] = {
                    (qh[0] & 0x08u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA,
                    (qh[0] & 0x80u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA,
                    (qh[1] & 0x08u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA,
                    (qh[1] & 0x80u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA
                };
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? dl1 : dl2;
                    const uint64_t g64 = iq1s_grid[idx[l]];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
                        emit(out_idx++, dl * (static_cast<float>(gv) + delta[l]));
                    }
                }
                qs += 4;
                qh += 2;
            }
            return;
        }
        case QT_IQ2_XXS: {
            const float d = rd_f16(b);
            const uint8_t* qs = b + 2;
            int out_idx = 0;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux0 = rd_u32(qs + 8 * ib32);
                const uint32_t aux1 = rd_u32(qs + 8 * ib32 + 4);
                const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t gidx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFu);
                    const uint64_t g64 = iq2xxs_grid[gidx];
                    const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = static_cast<uint8_t>((g64 >> (8 * j)) & 0xFFu);
                        const float sgn = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                        emit(out_idx++, db * static_cast<float>(gv) * sgn);
                    }
                }
            }
            return;
        }
        case QT_IQ2_XS: {
            const float d = rd_f16(b);
            const uint8_t* q8 = b + 2;
            const uint8_t* scales = b + 66;
            int out_idx = 0;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 15)) * 0.25f;
                const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q = rd_u16(q8 + 2 * (4 * ib32 + l));
                    const uint64_t g64 = iq2xs_grid[q & 511u];
                    const uint8_t signs = ksigns_iq2xs[q >> 9];
                    const float db = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = static_cast<uint8_t>((g64 >> (8 * j)) & 0xFFu);
                        const float sgn = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                        emit(out_idx++, db * static_cast<float>(gv) * sgn);
                    }
                }
            }
            return;
        }
        case QT_IQ2_S: {
            const float d = rd_f16(b);
            const uint8_t* qs = b + 2;
            const uint8_t* qh = b + 66;
            const uint8_t* scales = b + 74;
            const uint8_t* signs = qs + 32;
            int out_idx = 0;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 15)) * 0.25f;
                const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? db0 : db1;
                    const uint32_t gidx = static_cast<uint32_t>(qs[l])
                        | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                    const uint64_t g64 = iq2s_grid[gidx];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = static_cast<uint8_t>((g64 >> (8 * j)) & 0xFFu);
                        const float sgn = (signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                        emit(out_idx++, dl * static_cast<float>(gv) * sgn);
                    }
                }
                qs += 4;
                signs += 4;
            }
            return;
        }
        case QT_IQ3_XXS: {
            const float d = rd_f16(b);
            const uint8_t* qs = b + 2;
            const uint8_t* sas = b + 66;
            int out_idx = 0;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux32 = rd_u32(sas + 4 * ib32);
                const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
                    const uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                        const float s1 = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                        emit(out_idx + j, db * static_cast<float>(v1) * s1);
                    }
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                        const float s2 = (signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                        emit(out_idx + j + 4, db * static_cast<float>(v2) * s2);
                    }
                    out_idx += 8;
                }
                qs += 8;
            }
            return;
        }
        case QT_IQ3_S: {
            const float d = rd_f16(b);
            const uint8_t* qs = b + 2;
            const uint8_t* qh = b + 66;
            const uint8_t* signs = b + 74;
            const uint8_t* scales = b + 106;
            int out_idx = 0;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 >> 1] & 15));
                const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 >> 1] >> 4));
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = iq3s_grid[static_cast<uint32_t>(qs[2 * l + 0]) | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u)];
                    const uint32_t g2 = iq3s_grid[static_cast<uint32_t>(qs[2 * l + 1]) | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u)];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                        const float s1 = (signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                        emit(out_idx + j, db1 * static_cast<float>(v1) * s1);
                    }
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                        const float s2 = (signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                        emit(out_idx + j + 4, db1 * static_cast<float>(v2) * s2);
                    }
                    out_idx += 8;
                }
                qs += 8;
                signs += 4;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = iq3s_grid[static_cast<uint32_t>(qs[2 * l + 0]) | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u)];
                    const uint32_t g2 = iq3s_grid[static_cast<uint32_t>(qs[2 * l + 1]) | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u)];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                        const float s1 = (signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                        emit(out_idx + j, db2 * static_cast<float>(v1) * s1);
                    }
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                        const float s2 = (signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                        emit(out_idx + j + 4, db2 * static_cast<float>(v2) * s2);
                    }
                    out_idx += 8;
                }
                qh += 2;
                qs += 8;
                signs += 4;
            }
            return;
        }
        case QT_IQ4_XS: {
            const float d = rd_f16(b);
            const uint16_t sh = rd_u16(b + 2);
            const uint8_t* sl = b + 4;
            const uint8_t* qs = b + 8;
            int out_idx = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    emit(out_idx + j,      dl * static_cast<float>(kvalues_iq4nl[qs[j] & 15]));
                    emit(out_idx + j + 16, dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]));
                }
                out_idx += 32;
                qs += 16;
            }
            return;
        }
        case QT_RP2_IQ1: {
            const uint32_t dmask = rd_u32(b + 96);
            for (int lane = 0; lane < 32; ++lane) {
                const uint16_t q16 = rd_u16(b + lane * 2);
                const float dl = rd_f16(b + 64 + (lane >> 1) * 2);
                const float delta = ((dmask >> lane) & 1u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
                for (int j = 0; j < 8; ++j) {
                    const float g = static_cast<float>(static_cast<int>((q16 >> (2 * j)) & 3u) - 1);
                    emit(lane * 8 + j, dl * (g + delta));
                }
            }
            return;
        }
        case QT_RP3_Q3K: {
            const float d = rd_f16(b + 112);
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t bits24 = rd_u32(b + lane * 3);
                const float dl = d * static_cast<float>(static_cast<int8_t>(b[96 + (lane >> 1)]));
                for (int j = 0; j < 8; ++j) {
                    const int q = static_cast<int>((bits24 >> (3 * j)) & 7u) - 4;
                    emit(lane * 8 + j, dl * static_cast<float>(q));
                }
            }
            return;
        }
        case QT_RP3_IQ2: {
            static constexpr int8_t kLut[8] = {-43, -25, -8, 8, 25, 43, 0, 0};
            const float d = rd_f16(b + 112);
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t bits24 = rd_u32(b + lane * 3);
                const float dl = d * (0.5f + static_cast<float>(b[96 + (lane >> 1)])) * 0.25f;
                for (int j = 0; j < 8; ++j) {
                    emit(lane * 8 + j, dl * static_cast<float>(kLut[(bits24 >> (3 * j)) & 7u]));
                }
            }
            return;
        }
        default:
            return;
    }
}

__device__ __forceinline__ float wave32_reduce_sum_q(float val) {
    val += __shfl_down(val, 16);
    val += __shfl_down(val, 8);
    val += __shfl_down(val, 4);
    val += __shfl_down(val, 2);
    val += __shfl_down(val, 1);
    return val;
}

__device__ __forceinline__ float wave32_allreduce_max_q(float val) {
    val = fmaxf(val, __shfl_xor(val, 16));
    val = fmaxf(val, __shfl_xor(val, 8));
    val = fmaxf(val, __shfl_xor(val, 4));
    val = fmaxf(val, __shfl_xor(val, 2));
    val = fmaxf(val, __shfl_xor(val, 1));
    return val;
}

__device__ __forceinline__ int32_t wave32_allreduce_sum_i32(int32_t val) {
    val += __shfl_xor(val, 16);
    val += __shfl_xor(val, 8);
    val += __shfl_xor(val, 4);
    val += __shfl_xor(val, 2);
    val += __shfl_xor(val, 1);
    return val;
}

__device__ __forceinline__ int32_t rdna4_sdot4(int32_t a, int32_t b, int32_t c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + pa[0]*pb[0] + pa[1]*pb[1] + pa[2]*pb[2] + pa[3]*pb[3];
#endif
}

struct Q81Block {
    float   d;
    float   s;    // d * sum(q[0..31])
    int32_t q[8]; // 32 x int8_t packed into 8 x int32_t
};

static __device__ __constant__ const uint32_t kSignXor4[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu,
    0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu,
};
static __device__ __constant__ const uint32_t kSignAdd4[16] = {
    0x00000000u, 0x00000001u, 0x00000100u, 0x00000101u,
    0x00010000u, 0x00010001u, 0x00010100u, 0x00010101u,
    0x01000000u, 0x01000001u, 0x01000100u, 0x01000101u,
    0x01010000u, 0x01010001u, 0x01010100u, 0x01010101u,
};

// Zero-LDS 4-byte sign negation: for 4 unsigned bytes in `g` and 4 sign bits in `sg4` (0..15),
// negates byte i iff bit i of sg4 is 1. Uses 4 single-cycle VALU ops, 0 LDS reads!
__device__ __forceinline__ int32_t apply_sign4(uint32_t g, uint32_t sg4) {
    const uint32_t add4 = ((sg4 * 0x10204080u) & 0x80808080u) >> 7;
    const uint32_t xor4 = add4 * 0xFFu;
    return static_cast<int32_t>((g ^ xor4) + add4);
}

// Quantize F32 activation vector [n_elems] into Q81Block [n_elems / 32] (1 wave32 per 32 floats, 8 waves/WG).
__global__ __launch_bounds__(256) void quantize_q8_1_f32_kernel(
    const float* __restrict__ x,
    Q81Block* __restrict__    out,
    int32_t                   n_blocks
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int ib      = blockIdx.x * 8 + wave_id;
    if (ib >= n_blocks) {
        return;
    }

    const float v = x[static_cast<size_t>(ib) * 32 + lane];
    const float amax = wave32_allreduce_max_q(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t qi = __float2int_rn(v * inv_d);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;

    const int32_t sum_q = wave32_allreduce_sum_i32(qi);
    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));

    // Pack 4 consecutive lanes into 1 int32_t via shfl_down
    const uint32_t b0 = qb;
    const uint32_t b1 = __shfl_down(qb, 1);
    const uint32_t b2 = __shfl_down(qb, 2);
    const uint32_t b3 = __shfl_down(qb, 3);
    if ((lane & 3) == 0) {
        out[ib].q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        out[ib].d = d;
        out[ib].s = d * static_cast<float>(sum_q);
    }
}

__device__ __forceinline__ int32_t pack_i8x4(int32_t a, int32_t b, int32_t c, int32_t d) {
    return static_cast<int32_t>(
        (static_cast<uint32_t>(a) & 0xFFu)
        | ((static_cast<uint32_t>(b) & 0xFFu) << 8)
        | ((static_cast<uint32_t>(c) & 0xFFu) << 16)
        | ((static_cast<uint32_t>(d) & 0xFFu) << 24)
    );
}

// 1-lane = 32-element sub-block (ib32 = 0..7) Q8_1 dot helper for 4-superblock/wave GEMV.
// Eliminates 4x redundant scale/qh/aux loads and 4x FP32 FMA/conversions per 32 elements!
template <int QT>
__device__ __forceinline__ float dot_sb32_q8_1(
    const uint8_t*  b,
    int             ib32,
    const Q81Block& qx,
    const uint32_t* s_u32_lut,
    const uint64_t* s_u64_lut,
    const uint32_t* s_xor,
    const uint32_t* s_add,
    const uint8_t*  s_ksigns,
    const int8_t*   s_iq4nl
) {
    const int2 xa = *reinterpret_cast<const int2*>(&qx.q[0]);
    const int2 xb = *reinterpret_cast<const int2*>(&qx.q[2]);
    const int2 xc = *reinterpret_cast<const int2*>(&qx.q[4]);
    const int2 xd2 = *reinterpret_cast<const int2*>(&qx.q[6]);
    const int32_t xq[8] = {xa.x, xa.y, xb.x, xb.y, xc.x, xc.y, xd2.x, xd2.y};
    const float xd = qx.d;

    if constexpr (QT == QT_IQ3_S) {
        const float d = rd_f16(b);
        const uint8_t sc = b[106 + (ib32 >> 1)];
        const float db = d * static_cast<float>(1 + 2 * ((ib32 & 1) ? (sc >> 4) : (sc & 15)));
        const uint32_t qh = static_cast<uint32_t>(b[66 + ib32]);
        const uint32_t sg4 = rd_u32(b + 74 + 4 * ib32);
        const uint64_t qs8 = rd_u64(b + 2 + 8 * ib32);
        int32_t dot = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t q0 = static_cast<uint32_t>((qs8 >> (16 * l)) & 0xFFu);
            const uint32_t q1 = static_cast<uint32_t>((qs8 >> (16 * l + 8)) & 0xFFu);
            const uint32_t g1 = s_u32_lut[q0 | ((qh << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = s_u32_lut[q1 | ((qh << (7 - 2 * l)) & 256u)];
            const int32_t w0 = static_cast<int32_t>((g1 ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            const int32_t w1 = static_cast<int32_t>((g2 ^ s_xor[sg >> 4])  + s_add[sg >> 4]);
            dot = rdna4_sdot4(w1, xq[2 * l + 1], rdna4_sdot4(w0, xq[2 * l], dot));
        }
        return (db * xd) * static_cast<float>(dot);
    } else if constexpr (QT == QT_IQ3_XXS) {
        const float d = rd_f16(b);
        const uint32_t aux32 = rd_u32(b + 66 + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint64_t qs8 = rd_u64(b + 2 + 8 * ib32);
        int32_t dot = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
            const uint32_t q0 = static_cast<uint32_t>((qs8 >> (16 * l)) & 0xFFu);
            const uint32_t q1 = static_cast<uint32_t>((qs8 >> (16 * l + 8)) & 0xFFu);
            const int32_t w0 = static_cast<int32_t>((s_u32_lut[q0] ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            const int32_t w1 = static_cast<int32_t>((s_u32_lut[q1] ^ s_xor[sg >> 4])  + s_add[sg >> 4]);
            dot = rdna4_sdot4(w1, xq[2 * l + 1], rdna4_sdot4(w0, xq[2 * l], dot));
        }
        return (db * xd) * static_cast<float>(dot);
    } else if constexpr (QT == QT_IQ2_S) {
        const float d = rd_f16(b);
        const uint8_t sc = b[74 + ib32];
        const uint32_t qh = static_cast<uint32_t>(b[66 + ib32]);
        const uint32_t qs4 = rd_u32(b + 2 + 4 * ib32);
        const uint32_t sg4 = rd_u32(b + 34 + 4 * ib32);
        int32_t dot_lo = 0, dot_hi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t gidx = ((qs4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = s_u64_lut[gidx];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
            if (l < 2) {
                dot_lo = rdna4_sdot4(w1, xq[2 * l + 1], rdna4_sdot4(w0, xq[2 * l], dot_lo));
            } else {
                dot_hi = rdna4_sdot4(w1, xq[2 * l + 1], rdna4_sdot4(w0, xq[2 * l], dot_hi));
            }
        }
        const float s_lo = 0.5f + static_cast<float>(sc & 15);
        const float s_hi = 0.5f + static_cast<float>(sc >> 4);
        return (d * 0.25f * xd) * fmaf(s_lo, static_cast<float>(dot_lo), s_hi * static_cast<float>(dot_hi));
    } else if constexpr (QT == QT_IQ2_XS) {
        const float d = rd_f16(b);
        const uint8_t sc = b[66 + ib32];
        const uint64_t q4 = rd_u64(b + 2 + 8 * ib32);
        int32_t dot_lo = 0, dot_hi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = static_cast<uint32_t>((q4 >> (16 * l)) & 0xFFFFu);
            const uint64_t g64 = s_u64_lut[q & 511u];
            const uint8_t sg = s_ksigns[q >> 9];
            const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
            if (l < 2) {
                dot_lo = rdna4_sdot4(w1, xq[2 * l + 1], rdna4_sdot4(w0, xq[2 * l], dot_lo));
            } else {
                dot_hi = rdna4_sdot4(w1, xq[2 * l + 1], rdna4_sdot4(w0, xq[2 * l], dot_hi));
            }
        }
        const float s_lo = 0.5f + static_cast<float>(sc & 15);
        const float s_hi = 0.5f + static_cast<float>(sc >> 4);
        return (d * 0.25f * xd) * fmaf(s_lo, static_cast<float>(dot_lo), s_hi * static_cast<float>(dot_hi));
    } else if constexpr (QT == QT_IQ2_XXS) {
        const float d = rd_f16(b);
        const uint32_t aux0 = rd_u32(b + 2 + 8 * ib32);
        const uint32_t aux1 = rd_u32(b + 6 + 8 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        int32_t dot = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = s_u64_lut[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
            const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
            dot = rdna4_sdot4(w1, xq[2 * l + 1], rdna4_sdot4(w0, xq[2 * l], dot));
        }
        return (db * xd) * static_cast<float>(dot);
    } else if constexpr (QT == QT_IQ4_XS) {
        const float d = rd_f16(b);
        const uint16_t sh = rd_u16(b + 2);
        const int ls = ((b[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (((sh >> (2 * ib32)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib32;
        int32_t dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t p = rd_u32(qs + 4 * j);
            const int32_t w_lo = pack_i8x4(
                s_iq4nl[(p >>  0) & 15], s_iq4nl[(p >>  8) & 15],
                s_iq4nl[(p >> 16) & 15], s_iq4nl[(p >> 24) & 15]);
            const int32_t w_hi = pack_i8x4(
                s_iq4nl[(p >>  4) & 15], s_iq4nl[(p >> 12) & 15],
                s_iq4nl[(p >> 20) & 15], s_iq4nl[(p >> 28) & 15]);
            dot = rdna4_sdot4(w_lo, xq[j], dot);
            dot = rdna4_sdot4(w_hi, xq[4 + j], dot);
        }
        return (dl * xd) * static_cast<float>(dot);
    } else if constexpr (QT == QT_Q4_K) {
        const float d = rd_f16(b), mn = rd_f16(b + 2);
        const int j64 = ib32 >> 1, is_hi = ib32 & 1, hi = is_hi ? 4 : 0;
        uint8_t s_u8, m_u8;
        get_scale_min_k4(ib32, b + 4, s_u8, m_u8);
        const uint8_t* q = b + 16 + 32 * j64;
        int32_t dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int32_t w = static_cast<int32_t>((rd_u32(q + 4 * j) >> hi) & 0x0F0F0F0Fu);
            dot = rdna4_sdot4(w, xq[j], dot);
        }
        return fmaf(d * static_cast<float>(s_u8) * xd, static_cast<float>(dot), -mn * static_cast<float>(m_u8) * qx.s);
    }
    return 0.0f;
}

// Fast 4-superblock/wave (8 lanes/superblock, 1 lane = 32 elems) Q8_1 GEMV for IQ3/IQ2/IQ4_XS/Q4_K.
template <int QT, int BLK_BYTES>
__global__ __launch_bounds__(256, 4) void matmul_quant_q8_1_gemv256_4sb_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w,
    float* __restrict__          y,
    int32_t                      n,
    int32_t                      k
) {
    constexpr bool kNeedsSign = (QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S);
    constexpr bool kNeedsLds  = (kNeedsSign || QT == QT_IQ4_XS);
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == QT_IQ3_XXS) ? 256 : ((QT == QT_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == QT_IQ2_XXS) ? 256 : ((QT == QT_IQ2_XS) ? 512 : ((QT == QT_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == QT_IQ4_XS) ? 16 : 1];

    if constexpr (kNeedsSign) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4[threadIdx.x];
        }
    }
    if constexpr (QT == QT_IQ3_XXS) {
        s_u32_lut[threadIdx.x] = iq3xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ3_S) {
        s_u32_lut[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_u32_lut[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_XXS) {
        s_u64_lut[threadIdx.x] = iq2xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ2_XS) {
        s_u64_lut[threadIdx.x] = iq2xs_grid[threadIdx.x];
        s_u64_lut[threadIdx.x + 256] = iq2xs_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += 256) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) {
        if (threadIdx.x < 128) s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == QT_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    if constexpr (kNeedsLds) {
        LDS_BARRIER();
    }

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= n) return;

    const int n_blocks = k >> 8;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * BLK_BYTES;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int sb_off = lane >> 3; // 0..3
    const int ib32   = lane & 7;  // 0..7

    float acc = 0.0f;
    for (int ib = sb_off; ib < n_blocks; ib += 4) {
        const uint8_t* b = wr + static_cast<size_t>(ib) * BLK_BYTES;
        acc += dot_sb32_q8_1<QT>(b, ib32, xq[ib * 8 + ib32], s_u32_lut, s_u64_lut, s_xor, s_add, s_ksigns, s_iq4nl);
    }
    const float sum = wave32_reduce_sum_q(acc);
    if (lane == 0) y[row] = sum;
}

// Fast 1-row/wave Q8_1 + RDNA4 sudot4 + LDS-LUT GEMV for all 11 256-element superblock types.
template <int QT, int BLK_BYTES, int WAVES_PER_WG, int ROWS_PER_WAVE = 1>
__global__ __launch_bounds__(WAVES_PER_WG * 32, 4) void matmul_quant_q8_1_gemv256_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w,
    float* __restrict__          y,
    int32_t                      n,
    int32_t                      k
) {
    constexpr int NTHREADS = WAVES_PER_WG * 32;
    __shared__ uint32_t s_xor[(QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S) ? 16 : 1];
    __shared__ uint32_t s_add[(QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S) ? 16 : 1];
    if constexpr (QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4[threadIdx.x];
        }
    }

    __shared__ uint32_t s_u32_lut[(QT == QT_IQ3_XXS) ? 256 : ((QT == QT_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == QT_IQ2_XXS) ? 256 : ((QT == QT_IQ2_XS) ? 512 : ((QT == QT_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == QT_IQ4_XS) ? 16 : 1];

    if constexpr (QT == QT_IQ3_XXS) {
        for (int i = threadIdx.x; i < 256; i += NTHREADS) s_u32_lut[i] = iq3xxs_grid[i];
    } else if constexpr (QT == QT_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += NTHREADS) s_u32_lut[i] = iq3s_grid[i];
    } else if constexpr (QT == QT_IQ2_XXS) {
        for (int i = threadIdx.x; i < 256; i += NTHREADS) s_u64_lut[i] = iq2xxs_grid[i];
    } else if constexpr (QT == QT_IQ2_XS) {
        for (int i = threadIdx.x; i < 512; i += NTHREADS) s_u64_lut[i] = iq2xs_grid[i];
    } else if constexpr (QT == QT_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += NTHREADS) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) {
        if (threadIdx.x < 128) s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == QT_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    if constexpr (QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S || QT == QT_IQ4_XS) {
        LDS_BARRIER();
    }

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row0    = (blockIdx.x * WAVES_PER_WG + wave_id) * ROWS_PER_WAVE;
    if (row0 >= n) {
        return;
    }

    const int n_blocks = k >> 8;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * BLK_BYTES;

    const int ib32 = lane >> 2; // 0..7
    const int l    = lane & 3;  // 0..3
    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    for (int ib = 0; ib < n_blocks; ++ib) {
        const Q81Block& qx = xq[ib * 8 + ib32];
        const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
        const int32_t x0 = x01.x;
        const int32_t x1 = x01.y;
        const float   xd = qx.d;
        const float   xs = (QT == QT_Q4_K && l == 0) ? qx.s : 0.0f;
        const int32_t sx8_pre = (QT == QT_Q2_K || QT == QT_Q3_K || QT == QT_IQ1_S || QT == QT_IQ1_M || QT == QT_RP2_IQ1 || QT == QT_RP3_Q3K)
            ? rdna4_sdot4(0x01010101, x1, rdna4_sdot4(0x01010101, x0, 0))
            : 0;

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int row = row0 + r;
            if (row >= n) continue;
            const uint8_t* b = w + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(ib) * BLK_BYTES;

            if constexpr (QT == QT_IQ3_S) {
                const float d = rd_f16(b);
                const uint8_t sc = b[106 + (ib32 >> 1)];
                const float db = d * static_cast<float>(1 + 2 * ((ib32 & 1) ? (sc >> 4) : (sc & 15)));
                const uint8_t qh = b[66 + ib32];
                const uint8_t sg = b[74 + 4 * ib32 + l];
                const uint16_t qs2 = rd_u16(b + 2 + 8 * ib32 + 2 * l);
                const uint32_t g1 = s_u32_lut[(qs2 & 0xFFu) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = s_u32_lut[(qs2 >> 8)    | ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u)];
                const int32_t w0 = static_cast<int32_t>((g1 ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
                const int32_t w1 = static_cast<int32_t>((g2 ^ s_xor[sg >> 4])  + s_add[sg >> 4]);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                acc[r] = fmaf(db * xd, static_cast<float>(dot), acc[r]);
            } else if constexpr (QT == QT_IQ3_XXS) {
                const float d = rd_f16(b);
                const uint32_t aux32 = rd_u32(b + 66 + 4 * ib32);
                const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                const uint8_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
                const uint16_t qs2 = rd_u16(b + 2 + 8 * ib32 + 2 * l);
                const uint32_t g1 = s_u32_lut[qs2 & 0xFFu];
                const uint32_t g2 = s_u32_lut[qs2 >> 8];
                const int32_t w0 = static_cast<int32_t>((g1 ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
                const int32_t w1 = static_cast<int32_t>((g2 ^ s_xor[sg >> 4])  + s_add[sg >> 4]);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                acc[r] = fmaf(db * xd, static_cast<float>(dot), acc[r]);
            } else if constexpr (QT == QT_IQ2_S) {
                const float d = rd_f16(b);
                const uint8_t sc = b[74 + ib32];
                const float dl = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
                const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
                    | ((static_cast<uint32_t>(b[66 + ib32]) << (8 - 2 * l)) & 0x300u);
                const uint64_t g64 = s_u64_lut[gidx];
                const uint8_t sg = b[34 + 4 * ib32 + l];
                const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
                const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                acc[r] = fmaf(dl * xd, static_cast<float>(dot), acc[r]);
            } else if constexpr (QT == QT_IQ2_XS) {
                const float d = rd_f16(b);
                const uint8_t sc = b[66 + ib32];
                const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
                const uint16_t q = rd_u16(b + 2 + 2 * lane);
                const uint64_t g64 = s_u64_lut[q & 511u];
                const uint8_t sg = s_ksigns[q >> 9];
                const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
                const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                acc[r] = fmaf(db * xd, static_cast<float>(dot), acc[r]);
            } else if constexpr (QT == QT_IQ2_XXS) {
                const float d = rd_f16(b);
                const uint32_t aux0 = rd_u32(b + 2 + 8 * ib32);
                const uint32_t aux1 = rd_u32(b + 2 + 8 * ib32 + 4);
                const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                const uint64_t g64 = s_u64_lut[(aux0 >> (8 * l)) & 0xFFu];
                const uint8_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
                const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
                const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                acc[r] = fmaf(db * xd, static_cast<float>(dot), acc[r]);
            } else if constexpr (QT == QT_IQ1_S) {
                const float d = rd_f16(b);
                const uint16_t qh = rd_u16(b + 34 + 2 * ib32);
                const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
                const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
                    | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
                const uint64_t g64 = iq1s_grid[gidx];
                int32_t dot = rdna4_sdot4(static_cast<int32_t>(g64 >> 32), x1, rdna4_sdot4(static_cast<int32_t>(g64), x0, 0));
                acc[r] = fmaf(dl * xd, fmaf(delta, static_cast<float>(sx8_pre), static_cast<float>(dot)), acc[r]);
            } else if constexpr (QT == QT_IQ1_M) {
                const uint16_t sc0 = rd_u16(b + 48), sc1 = rd_u16(b + 50), sc2 = rd_u16(b + 52), sc3 = rd_u16(b + 54);
                const uint16_t s16 = static_cast<uint16_t>(
                    (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                __half dh; __builtin_memcpy(&dh, &s16, 2);
                const float d = __half2float(dh);
                const uint16_t scv = rd_u16(b + 48 + 2 * (ib32 >> 1));
                const int sh = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
                const float dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
                const uint8_t qh_b = b[32 + 2 * ib32 + (l >> 1)];
                const int qh_sh = 4 * (l & 1);
                const uint32_t gidx = static_cast<uint32_t>(b[4 * ib32 + l])
                    | (static_cast<uint32_t>((qh_b >> qh_sh) & 7) << 8);
                const float delta = ((qh_b >> qh_sh) & 8) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
                const uint64_t g64 = iq1s_grid[gidx];
                int32_t dot = rdna4_sdot4(static_cast<int32_t>(g64 >> 32), x1, rdna4_sdot4(static_cast<int32_t>(g64), x0, 0));
                acc[r] = fmaf(dl * xd, fmaf(delta, static_cast<float>(sx8_pre), static_cast<float>(dot)), acc[r]);
            } else if constexpr (QT == QT_IQ4_XS) {
                const float d = rd_f16(b);
                const uint16_t sh = rd_u16(b + 2);
                const int ls = ((b[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (((sh >> (2 * ib32)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qs = b + 8 + 16 * ib32 + 8 * (l & 1);
                const int hi = (l >= 2) ? 4 : 0;
                const uint32_t p0 = rd_u32(qs) >> hi, p1 = rd_u32(qs + 4) >> hi;
                const int32_t w0 = pack_i8x4(
                    s_iq4nl[(p0 >>  0) & 15], s_iq4nl[(p0 >>  8) & 15],
                    s_iq4nl[(p0 >> 16) & 15], s_iq4nl[(p0 >> 24) & 15]);
                const int32_t w1 = pack_i8x4(
                    s_iq4nl[(p1 >>  0) & 15], s_iq4nl[(p1 >>  8) & 15],
                    s_iq4nl[(p1 >> 16) & 15], s_iq4nl[(p1 >> 24) & 15]);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                acc[r] = fmaf(dl * xd, static_cast<float>(dot), acc[r]);
            } else if constexpr (QT == QT_Q4_K) {
                const float d = rd_f16(b), mn = rd_f16(b + 2);
                const int j64 = lane >> 3, is_hi = (lane >> 2) & 1;
                uint8_t s_u8, m_u8;
                get_scale_min_k4(2 * j64 + is_hi, b + 4, s_u8, m_u8);
                const float dl = d * static_cast<float>(s_u8), ml = mn * static_cast<float>(m_u8);
                const uint8_t* q = b + 16 + 32 * j64 + 8 * l;
                const int hi = is_hi ? 4 : 0;
                const int32_t w0 = static_cast<int32_t>((rd_u32(q)     >> hi) & 0x0F0F0F0Fu);
                const int32_t w1 = static_cast<int32_t>((rd_u32(q + 4) >> hi) & 0x0F0F0F0Fu);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                acc[r] = fmaf(dl * xd, static_cast<float>(dot), acc[r]);
                if (l == 0) acc[r] = fmaf(-ml, xs, acc[r]);
            } else if constexpr (QT == QT_Q2_K) {
                const float d = rd_f16(b + 80), mn = rd_f16(b + 82);
                const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
                const uint8_t sc = b[n128 * 8 + j * 2 + half16];
                const float dl = d * static_cast<float>(sc & 0xF), ml = mn * static_cast<float>(sc >> 4);
                const int shift = 2 * j;
                const uint8_t* q = b + 16 + n128 * 32 + half16 * 16 + sub8 * 8;
                const int32_t w0 = static_cast<int32_t>((rd_u32(q)     >> shift) & 0x03030303u);
                const int32_t w1 = static_cast<int32_t>((rd_u32(q + 4) >> shift) & 0x03030303u);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                acc[r] = fmaf(xd, fmaf(dl, static_cast<float>(dot), -ml * static_cast<float>(sx8_pre)), acc[r]);
            } else if constexpr (QT == QT_Q3_K) {
                const float d_all = rd_f16(b + 108);
                const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
                const int is = n128 * 8 + j * 2 + half16;
                const uint8_t sc_lo = (is < 8) ? (b[96 + is] & 0x0Fu) : ((b[96 + (is - 8)] >> 4) & 0x0Fu);
                const uint8_t sc_hi = (b[104 + (is & 3)] >> (2 * (is >> 2))) & 0x03u;
                const float dl = d_all * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
                const int shift = 2 * j, h_shift = n128 * 4 + j;
                const uint8_t* q  = b + 32 + n128 * 32 + half16 * 16 + sub8 * 8;
                const uint8_t* hm = b + half16 * 16 + sub8 * 8;
                const uint32_t h0 = ((rd_u32(hm)     >> h_shift) & 0x01010101u) << 2;
                const uint32_t h1 = ((rd_u32(hm + 4) >> h_shift) & 0x01010101u) << 2;
                const int32_t w0 = static_cast<int32_t>(((rd_u32(q)     >> shift) & 0x03030303u) | h0);
                const int32_t w1 = static_cast<int32_t>(((rd_u32(q + 4) >> shift) & 0x03030303u) | h1);
                int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)) - (sx8_pre << 2);
                acc[r] = fmaf(dl * xd, static_cast<float>(dot), acc[r]);
            } else if constexpr (QT == QT_RP2_IQ1) {
                const uint16_t q16 = rd_u16(b + lane * 2);
                const int32_t w0 = static_cast<int32_t>(
                    ((q16 >> 0) & 3u) | (((q16 >> 2) & 3u) << 8) | (((q16 >> 4) & 3u) << 16) | (((q16 >> 6) & 3u) << 24));
                const int32_t w1 = static_cast<int32_t>(
                    ((q16 >> 8) & 3u) | (((q16 >> 10) & 3u) << 8) | (((q16 >> 12) & 3u) << 16) | (((q16 >> 14) & 3u) << 24));
                const int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                const float dl = rd_f16(b + 64 + (lane >> 1) * 2);
                const float delta_m1 = ((rd_u32(b + 96) >> lane) & 1u) ? (-SWIK_IQ1S_DELTA - 1.0f) : (SWIK_IQ1S_DELTA - 1.0f);
                acc[r] = fmaf(dl * xd, fmaf(delta_m1, static_cast<float>(sx8_pre), static_cast<float>(dot)), acc[r]);
            } else if constexpr (QT == QT_RP3_Q3K) {
                const uint32_t bits24 = rd_u32(b + lane * 3);
                const int32_t w0 = static_cast<int32_t>(
                    (bits24 & 7u) | (((bits24 >> 3) & 7u) << 8) | (((bits24 >> 6) & 7u) << 16) | (((bits24 >> 9) & 7u) << 24));
                const int32_t w1 = static_cast<int32_t>(
                    ((bits24 >> 12) & 7u) | (((bits24 >> 15) & 7u) << 8) | (((bits24 >> 18) & 7u) << 16) | (((bits24 >> 21) & 7u) << 24));
                const int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)) - (sx8_pre << 2);
                const float dl = rd_f16(b + 112) * static_cast<float>(static_cast<int8_t>(b[96 + (lane >> 1)]));
                acc[r] = fmaf(dl * xd, static_cast<float>(dot), acc[r]);
            } else if constexpr (QT == QT_RP3_IQ2) {
                constexpr uint64_t kIq2Lut64 = 0x00002B1908F8E7D5ULL;
                const uint32_t bits24 = rd_u32(b + lane * 3);
                const int32_t w0 = static_cast<int32_t>(
                    ((kIq2Lut64 >> ((bits24 & 7u) * 8)) & 0xFFu)
                    | (((kIq2Lut64 >> (((bits24 >> 3) & 7u) * 8)) & 0xFFu) << 8)
                    | (((kIq2Lut64 >> (((bits24 >> 6) & 7u) * 8)) & 0xFFu) << 16)
                    | (((kIq2Lut64 >> (((bits24 >> 9) & 7u) * 8)) & 0xFFu) << 24));
                const int32_t w1 = static_cast<int32_t>(
                    ((kIq2Lut64 >> (((bits24 >> 12) & 7u) * 8)) & 0xFFu)
                    | (((kIq2Lut64 >> (((bits24 >> 15) & 7u) * 8)) & 0xFFu) << 8)
                    | (((kIq2Lut64 >> (((bits24 >> 18) & 7u) * 8)) & 0xFFu) << 16)
                    | (((kIq2Lut64 >> (((bits24 >> 21) & 7u) * 8)) & 0xFFu) << 24));
                const int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
                const float dl = rd_f16(b + 112) * (0.5f + static_cast<float>(b[96 + (lane >> 1)])) * 0.25f;
                acc[r] = fmaf(dl * xd, static_cast<float>(dot), acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const float sum = wave32_reduce_sum_q(acc[r]);
        if (lane == 0 && row0 + r < n) y[row0 + r] = sum;
    }
}

// Dedicated 2-row/wave Q3_K GEMV (+28% faster on cold DRAM by amortizing xq & sx8 across 2 rows!).
__global__ __launch_bounds__(256, 4) void matmul_quant_q8_1_gemv_q3_k_2row_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w,
    float* __restrict__          y,
    int32_t                      n,
    int32_t                      k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row0    = (blockIdx.x * 8 + wave_id) * 2;
    if (row0 >= n) return;

    const int n_blocks = k >> 8;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 110;
    const uint8_t* wr0 = w + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* wr1 = wr0 + row_bytes;
    const int ib32 = lane >> 2, l = lane & 3;
    const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
    const int is = n128 * 8 + j * 2 + half16;
    const int shift = 2 * j, h_shift = n128 * 4 + j;
    const int q_off = 32 + n128 * 32 + half16 * 16 + sub8 * 8;
    const int hm_off = half16 * 16 + sub8 * 8;
    const int sc_lo_off = (is < 8) ? (96 + is) : (96 + is - 8);
    const int sc_lo_sh  = (is < 8) ? 0 : 4;
    const int sc_hi_off = 104 + (is & 3);
    const int sc_hi_sh  = 2 * (is >> 2);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int ib = 0; ib < n_blocks; ++ib) {
        const Q81Block& qx = xq[ib * 8 + ib32];
        const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
        const float xd = qx.d;
        const int32_t sx8_4 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0)) << 2;
        const uint8_t* b0 = wr0 + static_cast<size_t>(ib) * 110;
        const uint8_t* b1 = wr1 + static_cast<size_t>(ib) * 110;
        {
            const uint8_t sc_lo = (b0[sc_lo_off] >> sc_lo_sh) & 0x0Fu;
            const uint8_t sc_hi = (b0[sc_hi_off] >> sc_hi_sh) & 0x03u;
            const float dl = rd_f16(b0 + 108) * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
            const uint32_t h0 = ((rd_u32(b0 + hm_off)     >> h_shift) & 0x01010101u) << 2;
            const uint32_t h1 = ((rd_u32(b0 + hm_off + 4) >> h_shift) & 0x01010101u) << 2;
            const int32_t w0 = static_cast<int32_t>(((rd_u32(b0 + q_off)     >> shift) & 0x03030303u) | h0);
            const int32_t w1 = static_cast<int32_t>(((rd_u32(b0 + q_off + 4) >> shift) & 0x03030303u) | h1);
            acc0 = fmaf(dl * xd, static_cast<float>(rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0)) - sx8_4), acc0);
        }
        if (row0 + 1 < n) {
            const uint8_t sc_lo = (b1[sc_lo_off] >> sc_lo_sh) & 0x0Fu;
            const uint8_t sc_hi = (b1[sc_hi_off] >> sc_hi_sh) & 0x03u;
            const float dl = rd_f16(b1 + 108) * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
            const uint32_t h0 = ((rd_u32(b1 + hm_off)     >> h_shift) & 0x01010101u) << 2;
            const uint32_t h1 = ((rd_u32(b1 + hm_off + 4) >> h_shift) & 0x01010101u) << 2;
            const int32_t w0 = static_cast<int32_t>(((rd_u32(b1 + q_off)     >> shift) & 0x03030303u) | h0);
            const int32_t w1 = static_cast<int32_t>(((rd_u32(b1 + q_off + 4) >> shift) & 0x03030303u) | h1);
            acc1 = fmaf(dl * xd, static_cast<float>(rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0)) - sx8_4), acc1);
        }
    }
    const float s0 = wave32_reduce_sum_q(acc0);
    const float s1 = wave32_reduce_sum_q(acc1);
    if (lane == 0) {
        y[row0] = s0;
        if (row0 + 1 < n) y[row0 + 1] = s1;
    }
}

// Fast Q8_1 + sudot4 GEMV for Q8_0 (32 elems, 34 B/block): 4 blocks/wave (8 lanes/block, 4 elems/lane).
__global__ __launch_bounds__(128) void matmul_quant_q8_1_gemv_q8_0_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w,
    float* __restrict__          y,
    int32_t                      n,
    int32_t                      k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= n) return;

    const int n_blocks = k >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int sub_blk = lane >> 3; // 0..3
    const int sub_q   = lane & 7;  // 0..7 (each = 4 bytes)

    float acc = 0.0f;
    for (int ib = sub_blk; ib < n_blocks; ib += 4) {
        const uint8_t* b = wr + static_cast<size_t>(ib) * 34;
        const int32_t w4 = static_cast<int32_t>(rd_u32(b + 2 + sub_q * 4));
        const int32_t dot = rdna4_sdot4(w4, xq[ib].q[sub_q], 0);
        acc = fmaf(rd_f16(b) * xq[ib].d, static_cast<float>(dot), acc);
    }
    acc = wave32_reduce_sum_q(acc);
    if (lane == 0) y[row] = acc;
}

// Split-K Q8_0 GEMV for small-N matrices (e.g. attn_k/attn_v 256x6656): 1 row per WG (4 waves/row).
__global__ __launch_bounds__(128) void matmul_quant_q8_1_gemv_q8_0_splitk_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w,
    float* __restrict__          y,
    int32_t                      n,
    int32_t                      k
) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;

    const int n_blocks = k >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int sub_blk = wave_id * 4 + (lane >> 3); // 0..15
    const int sub_q   = lane & 7;                  // 0..7

    float acc = 0.0f;
    for (int ib = sub_blk; ib < n_blocks; ib += 16) {
        const uint8_t* b = wr + static_cast<size_t>(ib) * 34;
        const int32_t w4 = static_cast<int32_t>(rd_u32(b + 2 + sub_q * 4));
        const int32_t dot = rdna4_sdot4(w4, xq[ib].q[sub_q], 0);
        acc = fmaf(rd_f16(b) * xq[ib].d, static_cast<float>(dot), acc);
    }
    acc = wave32_reduce_sum_q(acc);
    __shared__ float s_wave[4];
    if (lane == 0) s_wave[wave_id] = acc;
    LDS_BARRIER();
    if (threadIdx.x == 0) {
        y[row] = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
    }
}

// Fast Q8_1 + sudot4 + 1 KB LDS-LUT + 1-row/wave (8 rows/WG) GEMV for Q2_0 (64 elems, 18 B/block).
__global__ __launch_bounds__(256) void matmul_quant_q8_1_gemv_q2_0_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w,
    float* __restrict__          y,
    int32_t                      n,
    int32_t                      k
) {
    __shared__ int32_t s_q2_lut[256];
    s_q2_lut[threadIdx.x] = pack_i8x4(
        ((threadIdx.x >> 0) & 3) - 1,
        ((threadIdx.x >> 2) & 3) - 1,
        ((threadIdx.x >> 4) & 3) - 1,
        ((threadIdx.x >> 6) & 3) - 1
    );
    LDS_BARRIER();

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= n) return;

    const int n_blocks = k >> 6;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 18;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int sub_blk = lane >> 4; // 0..1
    const int sub_q   = lane & 15; // 0..15

    float acc = 0.0f;
    for (int ib = sub_blk; ib < n_blocks; ib += 2) {
        const Q81Block& qx = xq[ib * 2 + (sub_q >> 3)];
        const uint8_t* b = wr + static_cast<size_t>(ib) * 18;
        const int32_t w4 = s_q2_lut[b[2 + sub_q]];
        const int32_t dot = rdna4_sdot4(w4, qx.q[sub_q & 7], 0);
        acc = fmaf(rd_f16(b) * qx.d, static_cast<float>(dot), acc);
    }
    const float sum = wave32_reduce_sum_q(acc);
    if (lane == 0) y[row] = sum;
}

__device__ __forceinline__ float dot8_signed_bytes(
    uint64_t g64, uint8_t signs, float scale, float4 xa, float4 xb
) {
    float s = 0.0f;
    const float v0 = static_cast<float>((g64 >> 0) & 0xFFu)  * ((signs & 0x01u) ? -1.0f : 1.0f);
    const float v1 = static_cast<float>((g64 >> 8) & 0xFFu)  * ((signs & 0x02u) ? -1.0f : 1.0f);
    const float v2 = static_cast<float>((g64 >> 16) & 0xFFu) * ((signs & 0x04u) ? -1.0f : 1.0f);
    const float v3 = static_cast<float>((g64 >> 24) & 0xFFu) * ((signs & 0x08u) ? -1.0f : 1.0f);
    const float v4 = static_cast<float>((g64 >> 32) & 0xFFu) * ((signs & 0x10u) ? -1.0f : 1.0f);
    const float v5 = static_cast<float>((g64 >> 40) & 0xFFu) * ((signs & 0x20u) ? -1.0f : 1.0f);
    const float v6 = static_cast<float>((g64 >> 48) & 0xFFu) * ((signs & 0x40u) ? -1.0f : 1.0f);
    const float v7 = static_cast<float>((g64 >> 56) & 0xFFu) * ((signs & 0x80u) ? -1.0f : 1.0f);
    s = fmaf(v0, xa.x, fmaf(v1, xa.y, fmaf(v2, xa.z, v3 * xa.w)));
    s = fmaf(v4, xb.x, fmaf(v5, xb.y, fmaf(v6, xb.z, fmaf(v7, xb.w, s))));
    return scale * s;
}

__device__ __forceinline__ float dot8_iq3(
    uint32_t g1, uint32_t g2, uint8_t signs, float scale, float4 xa, float4 xb
) {
    const float v0 = static_cast<float>((g1 >> 0) & 0xFFu)  * ((signs & 0x01u) ? -1.0f : 1.0f);
    const float v1 = static_cast<float>((g1 >> 8) & 0xFFu)  * ((signs & 0x02u) ? -1.0f : 1.0f);
    const float v2 = static_cast<float>((g1 >> 16) & 0xFFu) * ((signs & 0x04u) ? -1.0f : 1.0f);
    const float v3 = static_cast<float>((g1 >> 24) & 0xFFu) * ((signs & 0x08u) ? -1.0f : 1.0f);
    const float v4 = static_cast<float>((g2 >> 0) & 0xFFu)  * ((signs & 0x10u) ? -1.0f : 1.0f);
    const float v5 = static_cast<float>((g2 >> 8) & 0xFFu)  * ((signs & 0x20u) ? -1.0f : 1.0f);
    const float v6 = static_cast<float>((g2 >> 16) & 0xFFu) * ((signs & 0x40u) ? -1.0f : 1.0f);
    const float v7 = static_cast<float>((g2 >> 24) & 0xFFu) * ((signs & 0x80u) ? -1.0f : 1.0f);
    float s = fmaf(v0, xa.x, fmaf(v1, xa.y, fmaf(v2, xa.z, v3 * xa.w)));
    s       = fmaf(v4, xb.x, fmaf(v5, xb.y, fmaf(v6, xb.z, fmaf(v7, xb.w, s))));
    return scale * s;
}

// Cooperative 32-lane-per-superblock dot for 256-element superblock formats:
// Lane `lane` (0..31) computes the 8 contiguous elements [lane*8 .. lane*8+7].
template <int QT>
__device__ __forceinline__ float coop_dot_256(const uint8_t* b, int lane, float4 xa, float4 xb) {
    if constexpr (QT == QT_IQ1_S) {
        const float d = rd_f16(b);
        const int ib = lane >> 2;
        const int l  = lane & 3;
        const uint16_t qh = rd_u16(b + 34 + 2 * ib);
        const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
        const float delta = (qh & 0x8000u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
        const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib + l])
            | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
        const uint64_t g64 = iq1s_grid[gidx];
        float s = 0.0f;
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >>  0) & 0xFFu)) + delta, xa.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >>  8) & 0xFFu)) + delta, xa.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 16) & 0xFFu)) + delta, xa.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 24) & 0xFFu)) + delta, xa.w, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 32) & 0xFFu)) + delta, xb.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 40) & 0xFFu)) + delta, xb.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 48) & 0xFFu)) + delta, xb.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 56) & 0xFFu)) + delta, xb.w, s);
        return dl * s;
    } else if constexpr (QT == QT_IQ1_M) {
        const uint16_t sc0 = rd_u16(b + 48);
        const uint16_t sc1 = rd_u16(b + 50);
        const uint16_t sc2 = rd_u16(b + 52);
        const uint16_t sc3 = rd_u16(b + 54);
        const uint16_t s16 = static_cast<uint16_t>(
            (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u)
        );
        __half dh;
        __builtin_memcpy(&dh, &s16, 2);
        const float d = __half2float(dh);
        const int ib = lane >> 2;
        const int l  = lane & 3;
        const uint16_t scv = rd_u16(b + 48 + 2 * (ib >> 1));
        const int sh = 6 * (ib & 1) + ((l >= 2) ? 3 : 0);
        const float dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
        const uint8_t qh_b = b[32 + 2 * ib + (l >> 1)];
        const int qh_sh = 4 * (l & 1);
        const uint32_t gidx = static_cast<uint32_t>(b[4 * ib + l])
            | (static_cast<uint32_t>((qh_b >> qh_sh) & 7) << 8);
        const float delta = ((qh_b >> qh_sh) & 8) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
        const uint64_t g64 = iq1s_grid[gidx];
        float s = 0.0f;
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >>  0) & 0xFFu)) + delta, xa.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >>  8) & 0xFFu)) + delta, xa.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 16) & 0xFFu)) + delta, xa.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 24) & 0xFFu)) + delta, xa.w, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 32) & 0xFFu)) + delta, xb.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 40) & 0xFFu)) + delta, xb.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 48) & 0xFFu)) + delta, xb.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((g64 >> 56) & 0xFFu)) + delta, xb.w, s);
        return dl * s;
    } else if constexpr (QT == QT_IQ2_XXS) {
        const float d = rd_f16(b);
        const int ib32 = lane >> 2;
        const int l    = lane & 3;
        const uint32_t aux0 = rd_u32(b + 2 + 8 * ib32);
        const uint32_t aux1 = rd_u32(b + 2 + 8 * ib32 + 4);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        const uint64_t g64 = iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
        const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
        return dot8_signed_bytes(g64, signs, db, xa, xb);
    } else if constexpr (QT == QT_IQ2_XS) {
        const float d = rd_f16(b);
        const int ib32 = lane >> 2;
        const int l    = lane & 3;
        const uint8_t sc = b[66 + ib32];
        const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
        const uint16_t q = rd_u16(b + 2 + 2 * lane);
        const uint64_t g64 = iq2xs_grid[q & 511u];
        const uint8_t signs = ksigns_iq2xs[q >> 9];
        return dot8_signed_bytes(g64, signs, db, xa, xb);
    } else if constexpr (QT == QT_IQ2_S) {
        const float d = rd_f16(b);
        const int ib32 = lane >> 2;
        const int l    = lane & 3;
        const uint8_t sc = b[74 + ib32];
        const float dl = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
        const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
            | ((static_cast<uint32_t>(b[66 + ib32]) << (8 - 2 * l)) & 0x300u);
        const uint64_t g64 = iq2s_grid[gidx];
        const uint8_t signs = b[34 + 4 * ib32 + l];
        return dot8_signed_bytes(g64, signs, dl, xa, xb);
    } else if constexpr (QT == QT_IQ3_XXS) {
        const float d = rd_f16(b);
        const int ib32 = lane >> 2;
        const int l    = lane & 3;
        const uint32_t aux32 = rd_u32(b + 66 + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
        const uint32_t g1 = iq3xxs_grid[b[2 + 8 * ib32 + 2 * l + 0]];
        const uint32_t g2 = iq3xxs_grid[b[2 + 8 * ib32 + 2 * l + 1]];
        return dot8_iq3(g1, g2, signs, db, xa, xb);
    } else if constexpr (QT == QT_IQ3_S) {
        const float d = rd_f16(b);
        const int ib32  = lane >> 2;
        const int l     = lane & 3;
        const uint8_t sc = b[106 + (ib32 >> 1)];
        const float db = d * static_cast<float>(1 + 2 * ((ib32 & 1) ? (sc >> 4) : (sc & 15)));
        const uint8_t qh = b[66 + ib32];
        const uint8_t* qs = b + 2 + 8 * ib32;
        const uint8_t signs = b[74 + 4 * ib32 + l];
        const uint32_t g1 = iq3s_grid[static_cast<uint32_t>(qs[2 * l + 0]) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = iq3s_grid[static_cast<uint32_t>(qs[2 * l + 1]) | ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u)];
        return dot8_iq3(g1, g2, signs, db, xa, xb);
    } else if constexpr (QT == QT_IQ4_XS) {
        const float d = rd_f16(b);
        const uint16_t sh = rd_u16(b + 2);
        const int ib  = lane >> 2;
        const int sub = lane & 3;
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib + 8 * (sub & 1);
        const int hi = (sub >= 2) ? 4 : 0;
        float s = 0.0f;
        s = fmaf(static_cast<float>(kvalues_iq4nl[(qs[0] >> hi) & 15]), xa.x, s);
        s = fmaf(static_cast<float>(kvalues_iq4nl[(qs[1] >> hi) & 15]), xa.y, s);
        s = fmaf(static_cast<float>(kvalues_iq4nl[(qs[2] >> hi) & 15]), xa.z, s);
        s = fmaf(static_cast<float>(kvalues_iq4nl[(qs[3] >> hi) & 15]), xa.w, s);
        s = fmaf(static_cast<float>(kvalues_iq4nl[(qs[4] >> hi) & 15]), xb.x, s);
        s = fmaf(static_cast<float>(kvalues_iq4nl[(qs[5] >> hi) & 15]), xb.y, s);
        s = fmaf(static_cast<float>(kvalues_iq4nl[(qs[6] >> hi) & 15]), xb.z, s);
        s = fmaf(static_cast<float>(kvalues_iq4nl[(qs[7] >> hi) & 15]), xb.w, s);
        return dl * s;
    } else if constexpr (QT == QT_Q4_K) {
        const float d  = rd_f16(b);
        const float mn = rd_f16(b + 2);
        const int j64   = lane >> 3;
        const int is_hi = (lane >> 2) & 1;
        const int sub   = lane & 3;
        uint8_t s_u8, m_u8;
        get_scale_min_k4(2 * j64 + is_hi, b + 4, s_u8, m_u8);
        const float dl = d * static_cast<float>(s_u8);
        const float ml = mn * static_cast<float>(m_u8);
        const uint8_t* q = b + 16 + 32 * j64 + 8 * sub;
        const int hi = is_hi ? 4 : 0;
        float sq = 0.0f;
        sq = fmaf(static_cast<float>((q[0] >> hi) & 15), xa.x, sq);
        sq = fmaf(static_cast<float>((q[1] >> hi) & 15), xa.y, sq);
        sq = fmaf(static_cast<float>((q[2] >> hi) & 15), xa.z, sq);
        sq = fmaf(static_cast<float>((q[3] >> hi) & 15), xa.w, sq);
        sq = fmaf(static_cast<float>((q[4] >> hi) & 15), xb.x, sq);
        sq = fmaf(static_cast<float>((q[5] >> hi) & 15), xb.y, sq);
        sq = fmaf(static_cast<float>((q[6] >> hi) & 15), xb.z, sq);
        sq = fmaf(static_cast<float>((q[7] >> hi) & 15), xb.w, sq);
        const float sx = (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
        return fmaf(dl, sq, -ml * sx);
    } else if constexpr (QT == QT_Q2_K) {
        const float d  = rd_f16(b + 80);
        const float mn = rd_f16(b + 82);
        const int n128   = lane >> 4;
        const int j      = (lane >> 2) & 3;
        const int half16 = (lane >> 1) & 1;
        const int sub8   = lane & 1;
        const uint8_t sc = b[n128 * 8 + j * 2 + half16];
        const float dl = d * static_cast<float>(sc & 0xF);
        const float ml = mn * static_cast<float>(sc >> 4);
        const int shift = 2 * j;
        const uint8_t* q = b + 16 + n128 * 32 + half16 * 16 + sub8 * 8;
        float sq = 0.0f;
        sq = fmaf(static_cast<float>((q[0] >> shift) & 3), xa.x, sq);
        sq = fmaf(static_cast<float>((q[1] >> shift) & 3), xa.y, sq);
        sq = fmaf(static_cast<float>((q[2] >> shift) & 3), xa.z, sq);
        sq = fmaf(static_cast<float>((q[3] >> shift) & 3), xa.w, sq);
        sq = fmaf(static_cast<float>((q[4] >> shift) & 3), xb.x, sq);
        sq = fmaf(static_cast<float>((q[5] >> shift) & 3), xb.y, sq);
        sq = fmaf(static_cast<float>((q[6] >> shift) & 3), xb.z, sq);
        sq = fmaf(static_cast<float>((q[7] >> shift) & 3), xb.w, sq);
        const float sx = (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
        return fmaf(dl, sq, -ml * sx);
    } else if constexpr (QT == QT_Q3_K) {
        const float d_all = rd_f16(b + 108);
        const int n128   = lane >> 4;
        const int j      = (lane >> 2) & 3;
        const int half16 = (lane >> 1) & 1;
        const int sub8   = lane & 1;
        const int is = n128 * 8 + j * 2 + half16;
        // Extract 6-bit scale `scales[is]` directly from b[96..107]
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        uint32_t aux[4];
        aux[0] = rd_u32(b + 96);
        aux[1] = rd_u32(b + 100);
        aux[2] = rd_u32(b + 104);
        aux[3] = 0;
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t sc = reinterpret_cast<const int8_t*>(aux)[is];
        const float dl = d_all * static_cast<float>(sc - 32);
        const int shift = 2 * j;
        const uint8_t m_bit = static_cast<uint8_t>(1u << (n128 * 4 + j));
        const uint8_t* q  = b + 32 + n128 * 32 + half16 * 16 + sub8 * 8;
        const uint8_t* hm = b + half16 * 16 + sub8 * 8;
        float s = 0.0f;
        s = fmaf(static_cast<float>(static_cast<int8_t>((q[0] >> shift) & 3) - ((hm[0] & m_bit) ? 0 : 4)), xa.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((q[1] >> shift) & 3) - ((hm[1] & m_bit) ? 0 : 4)), xa.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((q[2] >> shift) & 3) - ((hm[2] & m_bit) ? 0 : 4)), xa.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((q[3] >> shift) & 3) - ((hm[3] & m_bit) ? 0 : 4)), xa.w, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((q[4] >> shift) & 3) - ((hm[4] & m_bit) ? 0 : 4)), xb.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((q[5] >> shift) & 3) - ((hm[5] & m_bit) ? 0 : 4)), xb.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((q[6] >> shift) & 3) - ((hm[6] & m_bit) ? 0 : 4)), xb.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((q[7] >> shift) & 3) - ((hm[7] & m_bit) ? 0 : 4)), xb.w, s);
        return dl * s;
    } else {
        return 0.0f;
    }
}

// Templated 2-row-per-wave cooperative GEMV for 256-elem superblocks (M == 1 decode).
// All 32 lanes cooperate on every superblock -> 100% coalesced X & W, 0 idle lanes!
template <int QT, int BLK_BYTES>
__global__ __launch_bounds__(128) void matmul_quant_gemv256_2row_kernel(
    const float* __restrict__   x,
    const uint8_t* __restrict__ w,
    float* __restrict__         y,
    int32_t                     n,
    int32_t                     k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= n) {
        return;
    }

    const int n_blocks = k >> 8; // k / 256
    const size_t row_bytes = static_cast<size_t>(n_blocks) * BLK_BYTES;
    const bool has1 = (row0 + 1) < n;
    const uint8_t* w0 = w + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;
    const float4*  x4 = reinterpret_cast<const float4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int ib = 0; ib < n_blocks; ++ib) {
        const int x4_base = (ib << 6) + (lane << 1); // ib*64 + lane*2 float4s
        const float4 xa = x4[x4_base];
        const float4 xb = x4[x4_base + 1];
        acc0 += coop_dot_256<QT>(w0 + static_cast<size_t>(ib) * BLK_BYTES, lane, xa, xb);
        if (has1) {
            acc1 += coop_dot_256<QT>(w1 + static_cast<size_t>(ib) * BLK_BYTES, lane, xa, xb);
        }
    }

    acc0 = wave32_reduce_sum_q(acc0);
    if (has1) acc1 = wave32_reduce_sum_q(acc1);
    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
    }
}

// Cooperative 2-row-per-wave GEMV for Q8_0 (32 elems, 34 bytes/block): 1 elem/lane/block.
__global__ __launch_bounds__(128) void matmul_quant_gemv_q8_0_kernel(
    const float* __restrict__   x,
    const uint8_t* __restrict__ w,
    float* __restrict__         y,
    int32_t                     n,
    int32_t                     k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= n) return;

    const int n_blocks = k >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34;
    const bool has1 = (row0 + 1) < n;
    const uint8_t* w0 = w + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int ib = 0; ib < n_blocks; ++ib) {
        const float xv = x[(ib << 5) + lane];
        const uint8_t* b0 = w0 + static_cast<size_t>(ib) * 34;
        acc0 = fmaf(static_cast<float>(static_cast<int8_t>(b0[2 + lane])) * rd_f16(b0), xv, acc0);
        if (has1) {
            const uint8_t* b1 = w1 + static_cast<size_t>(ib) * 34;
            acc1 = fmaf(static_cast<float>(static_cast<int8_t>(b1[2 + lane])) * rd_f16(b1), xv, acc1);
        }
    }
    acc0 = wave32_reduce_sum_q(acc0);
    if (has1) acc1 = wave32_reduce_sum_q(acc1);
    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
    }
}

// Cooperative 2-row-per-wave GEMV for Q2_0 (64 elems, 18 bytes/block): 2 elems/lane/block.
__global__ __launch_bounds__(128) void matmul_quant_gemv_q2_0_kernel(
    const float* __restrict__   x,
    const uint8_t* __restrict__ w,
    float* __restrict__         y,
    int32_t                     n,
    int32_t                     k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= n) return;

    const int n_blocks = k >> 6;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 18;
    const bool has1 = (row0 + 1) < n;
    const uint8_t* w0 = w + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;
    const int e0 = lane << 1;
    const int byte_off = 2 + (e0 >> 2);
    const int bit_sh   = (e0 & 3) * 2;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int ib = 0; ib < n_blocks; ++ib) {
        const float x0 = x[(ib << 6) + e0];
        const float x1 = x[(ib << 6) + e0 + 1];
        const uint8_t* b0 = w0 + static_cast<size_t>(ib) * 18;
        const uint8_t q0_b = b0[byte_off];
        const float d0 = rd_f16(b0);
        acc0 = fmaf(static_cast<float>(((q0_b >> bit_sh) & 3) - 1) * d0, x0, acc0);
        acc0 = fmaf(static_cast<float>(((q0_b >> (bit_sh + 2)) & 3) - 1) * d0, x1, acc0);
        if (has1) {
            const uint8_t* b1 = w1 + static_cast<size_t>(ib) * 18;
            const uint8_t q1_b = b1[byte_off];
            const float d1 = rd_f16(b1);
            acc1 = fmaf(static_cast<float>(((q1_b >> bit_sh) & 3) - 1) * d1, x0, acc1);
            acc1 = fmaf(static_cast<float>(((q1_b >> (bit_sh + 2)) & 3) - 1) * d1, x1, acc1);
        }
    }
    acc0 = wave32_reduce_sum_q(acc0);
    if (has1) acc1 = wave32_reduce_sum_q(acc1);
    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
    }
}

__global__ void dequantize_row_f32_kernel(
    const uint8_t* __restrict__ src,
    float* __restrict__         dst,
    int32_t                     ggml_type,
    int32_t                     n_blocks,
    int32_t                     blk_elems,
    int32_t                     blk_bytes
) {
    const int ib = blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= n_blocks) {
        return;
    }
    const uint8_t* b = src + static_cast<size_t>(ib) * blk_bytes;
    float* out = dst + static_cast<size_t>(ib) * blk_elems;
    dequant_block_emit(ggml_type, b, [&](int idx, float val) {
        out[idx] = val;
    });
}

// Quantized matmul: Y[m, n] = sum_{j=0..k-1} X[m, j] * dequant(W[n, j])
// 1 wave32 per output element (4 waves/block = 128 threads), exact F32 activations & accumulation.
__global__ __launch_bounds__(128) void matmul_quant_f32_kernel(
    const float* __restrict__   x,
    const uint8_t* __restrict__ w,
    float* __restrict__         y,
    int32_t                     ggml_type,
    int32_t                     m,
    int32_t                     n,
    int32_t                     k,
    int32_t                     blk_elems,
    int32_t                     blk_bytes
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int out_n   = blockIdx.x * 4 + wave_id;
    const int tok_m   = blockIdx.y;
    if (out_n >= n || tok_m >= m) {
        return;
    }

    const int n_blocks = k / blk_elems;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * blk_bytes;
    const uint8_t* w_row = w + static_cast<size_t>(out_n) * row_bytes;
    const float*   x_row = x + static_cast<size_t>(tok_m) * k;

    float acc = 0.0f;
    for (int ib = lane; ib < n_blocks; ib += 32) {
        const uint8_t* b = w_row + static_cast<size_t>(ib) * blk_bytes;
        const float*   xb = x_row + static_cast<size_t>(ib) * blk_elems;
        dequant_block_emit(ggml_type, b, [&](int idx, float val) {
            acc = fmaf(val, xb[idx], acc);
        });
    }

    acc = wave32_reduce_sum_q(acc);
    if (lane == 0) {
        y[static_cast<size_t>(tok_m) * n + out_n] = acc;
    }
}

} // namespace

extern "C" {

int32_t my_hip_dequantize_row_f32(
    const uint8_t* src,
    float*         dst,
    int32_t        ggml_type,
    int32_t        n_elems,
    void*          stream
) {
    const int blk_elems = quant_block_elems(ggml_type);
    const int blk_bytes = quant_block_bytes(ggml_type);
    if (blk_bytes <= 0 || n_elems <= 0 || (n_elems % blk_elems) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int n_blocks = n_elems / blk_elems;
    const dim3 block(128);
    const dim3 grid((n_blocks + 127) / 128);
    hipLaunchKernelGGL(
        dequantize_row_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        src, dst, ggml_type, n_blocks, blk_elems, blk_bytes
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_quant_f32(
    const float*   x,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
) {
    const int blk_elems = quant_block_elems(ggml_type);
    const int blk_bytes = quant_block_bytes(ggml_type);
    if (blk_bytes <= 0 || m <= 0 || n <= 0 || k <= 0 || (k % blk_elems) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (m == 1) {
        const dim3 block(128);
        const dim3 grid((n + 7) / 8); // 4 waves/block * 2 rows/wave = 8 rows/block
        hipStream_t s = static_cast<hipStream_t>(stream);
        switch (ggml_type) {
            case QT_Q8_0:    hipLaunchKernelGGL(matmul_quant_gemv_q8_0_kernel, grid, block, 0, s, x, w, y, n, k); break;
            case QT_Q2_0:    hipLaunchKernelGGL(matmul_quant_gemv_q2_0_kernel, grid, block, 0, s, x, w, y, n, k); break;
            case QT_Q2_K:    hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_Q2_K, 84>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_Q3_K:    hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_Q3_K, 110>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_Q4_K:    hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_Q4_K, 144>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_IQ1_S:   hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_IQ1_S, 50>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_IQ1_M:   hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_IQ1_M, 56>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_IQ2_XXS: hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_IQ2_XXS, 66>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_IQ2_XS:  hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_IQ2_XS, 74>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_IQ2_S:   hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_IQ2_S, 82>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_IQ3_XXS: hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_IQ3_XXS, 98>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_IQ3_S:   hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_IQ3_S, 110>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_IQ4_XS:  hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_IQ4_XS, 136>), grid, block, 0, s, x, w, y, n, k); break;
            case QT_RP2_IQ1: hipLaunchKernelGGL((matmul_quant_gemv256_2row_kernel<QT_RP2_IQ1, 100>), grid, block, 0, s, x, w, y, n, k); break;
            default:         return static_cast<int32_t>(hipErrorInvalidValue);
        }
        return static_cast<int32_t>(hipGetLastError());
    }
    const dim3 block(128);
    const dim3 grid((n + 3) / 4, m);
    hipLaunchKernelGGL(
        matmul_quant_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, w, y, ggml_type, m, n, k, blk_elems, blk_bytes
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_quantize_q8_1_f32(
    const float* x,
    uint8_t*     out_q8_1,
    int32_t      n_elems,
    void*        stream
) {
    if (n_elems <= 0 || (n_elems & 31) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int n_blocks = n_elems >> 5;
    const dim3 block(256);
    const dim3 grid((n_blocks + 7) >> 3);
    hipLaunchKernelGGL(
        quantize_q8_1_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, reinterpret_cast<Q81Block*>(out_q8_1), n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_quant_q8_1_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        n,
    int32_t        k,
    void*          stream
) {
    const int blk_elems = quant_block_elems(ggml_type);
    const int blk_bytes = quant_block_bytes(ggml_type);
    if (blk_bytes <= 0 || n <= 0 || k <= 0 || (k % blk_elems) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block128(128);
    const dim3 block256(256);
    const dim3 grid4((n + 3) / 4);
    const dim3 grid8((n + 7) / 8);
    const dim3 grid16((n + 15) / 16);
    hipStream_t s = static_cast<hipStream_t>(stream);
    const Q81Block* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    switch (ggml_type) {
        case QT_Q8_0:
            if (n <= 512) {
                hipLaunchKernelGGL(matmul_quant_q8_1_gemv_q8_0_splitk_kernel, dim3(n), block128, 0, s, xq, w, y, n, k);
            } else {
                hipLaunchKernelGGL(matmul_quant_q8_1_gemv_q8_0_kernel, grid4, block128, 0, s, xq, w, y, n, k);
            }
            break;
        case QT_Q2_0:    hipLaunchKernelGGL(matmul_quant_q8_1_gemv_q2_0_kernel, grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_Q2_K:    hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_kernel<QT_Q2_K, 84, 8, 1>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_Q3_K:    hipLaunchKernelGGL(matmul_quant_q8_1_gemv_q3_k_2row_kernel, grid16, block256, 0, s, xq, w, y, n, k); break;
        case QT_Q4_K:    hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_4sb_kernel<QT_Q4_K, 144>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_IQ1_S:   hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_kernel<QT_IQ1_S, 50, 8, 1>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_IQ1_M:   hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_kernel<QT_IQ1_M, 56, 8, 1>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_IQ2_XXS: hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_4sb_kernel<QT_IQ2_XXS, 66>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_IQ2_XS:  hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_4sb_kernel<QT_IQ2_XS, 74>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_IQ2_S:   hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_4sb_kernel<QT_IQ2_S, 82>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_IQ3_XXS: hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_4sb_kernel<QT_IQ3_XXS, 98>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_IQ3_S:   hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_4sb_kernel<QT_IQ3_S, 110>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_IQ4_XS:  hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_4sb_kernel<QT_IQ4_XS, 136>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_RP2_IQ1: hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_kernel<QT_RP2_IQ1, 100, 8, 1>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_RP3_Q3K: hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_kernel<QT_RP3_Q3K, 116, 8>), grid8, block256, 0, s, xq, w, y, n, k); break;
        case QT_RP3_IQ2: hipLaunchKernelGGL((matmul_quant_q8_1_gemv256_kernel<QT_RP3_IQ2, 116, 8>), grid8, block256, 0, s, xq, w, y, n, k); break;
        default:         return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

// ============================================================================
// Fused Glimmer Decode Kernels (Q8_1 producers + QK-Norm/RoPE/KV-Write + KV Q8_0)
// ============================================================================

__device__ __forceinline__ void wave32_emit_q8_1_reg(
    float v, int lane, Q81Block* out_blk
) {
    const float amax = wave32_allreduce_max_q(fabsf(v));
    const float d  = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t qi = static_cast<int32_t>(rintf(v * id));
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    const int32_t qsum = wave32_allreduce_sum_i32(qi);
    const uint32_t b0 = static_cast<uint32_t>(qi) & 0xFFu;
    const uint32_t b1 = static_cast<uint32_t>(__shfl_down(qi, 1)) & 0xFFu;
    const uint32_t b2 = static_cast<uint32_t>(__shfl_down(qi, 2)) & 0xFFu;
    const uint32_t b3 = static_cast<uint32_t>(__shfl_down(qi, 3)) & 0xFFu;
    if ((lane & 3) == 0) {
        out_blk->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        out_blk->d = d;
        out_blk->s = d * static_cast<float>(qsum);
    }
}

// Fast register-cached fused post_norm + add + next_rms_norm + Q8_1 for dim == 6656 (32 waves x 7 blocks).
__global__ __launch_bounds__(1024) void post_norm_add_rms_norm_eps_q8_1_6656_kernel(
    float* __restrict__       x,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    Q81Block* __restrict__    out_q8_1,
    float                     post_eps,
    float                     next_eps
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave_id = tid >> 5; // 0..31
    __shared__ float s_sum[32];

    float d_reg[7];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int blk = j * 32 + wave_id;
        if (blk < 208) {
            const int idx = (blk << 5) + lane;
            const float v = delta[idx];
            d_reg[j] = v;
            ss = fmaf(v, v, ss);
        }
    }
    ss = wave32_reduce_sum_q(ss);
    if (lane == 0) s_sum[wave_id] = ss;
    __syncthreads();
    if (wave_id == 0) {
        const float tot = wave32_reduce_sum_q(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrtf(tot * (1.0f / 6656.0f) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_sum[0];

    float nv[7];
    float ss2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int blk = j * 32 + wave_id;
        if (blk < 208) {
            const int idx = (blk << 5) + lane;
            const float val = fmaf(d_reg[j] * inv_post, post_w[idx], x[idx]);
            x[idx] = val;
            nv[j] = val;
            ss2 = fmaf(val, val, ss2);
        }
    }
    ss2 = wave32_reduce_sum_q(ss2);
    if (lane == 0) s_sum[wave_id] = ss2;
    __syncthreads();
    if (wave_id == 0) {
        const float tot = wave32_reduce_sum_q(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrtf(tot * (1.0f / 6656.0f) + next_eps);
    }
    __syncthreads();
    const float inv_next = s_sum[0];

    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int blk = j * 32 + wave_id;
        if (blk < 208) {
            const int idx = (blk << 5) + lane;
            const float v = nv[j] * inv_next * next_w[idx];
            wave32_emit_q8_1_reg(v, lane, &out_q8_1[blk]);
        }
    }
}

__global__ __launch_bounds__(256) void post_norm_add_rms_norm_eps_q8_1_kernel(
    float* __restrict__       x,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    Q81Block* __restrict__    out_q8_1,
    int32_t                   dim,
    float                     post_eps,
    float                     next_eps
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    __shared__ float s_sum[8];

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = delta[i];
        ss = fmaf(v, v, ss);
    }
    ss = wave32_reduce_sum_q(ss);
    if (lane == 0) s_sum[wave_id] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        s_sum[0] = rsqrtf(tot / static_cast<float>(dim) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_sum[0];

    float ss2 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float nv = fmaf(delta[i] * inv_post, post_w[i], x[i]);
        x[i] = nv;
        ss2 = fmaf(nv, nv, ss2);
    }
    ss2 = wave32_reduce_sum_q(ss2);
    if (lane == 0) s_sum[wave_id] = ss2;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        s_sum[0] = rsqrtf(tot / static_cast<float>(dim) + next_eps);
    }
    __syncthreads();
    const float inv_next = s_sum[0];

    const int n_blocks = dim >> 5;
    for (int blk = wave_id; blk < n_blocks; blk += 8) {
        const int idx = (blk << 5) + lane;
        const float v = x[idx] * inv_next * next_w[idx];
        wave32_emit_q8_1_reg(v, lane, &out_q8_1[blk]);
    }
}

__global__ __launch_bounds__(128) void sigmoid_elem_gate_q8_1_kernel(
    const float* __restrict__ attn_out,
    const float* __restrict__ gate,
    Q81Block* __restrict__    out_q8_1,
    int32_t                   n_blocks
) {
    const int lane = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + wave_id;
    if (blk >= n_blocks) return;
    const int idx = (blk << 5) + lane;
    const float sig = 1.0f / (1.0f + expf(-gate[idx]));
    const float v = attn_out[idx] * sig;
    wave32_emit_q8_1_reg(v, lane, &out_q8_1[blk]);
}

__global__ __launch_bounds__(128) void swiglu_q8_1_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    Q81Block* __restrict__    out_q8_1,
    int32_t                   n_blocks
) {
    const int lane = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + wave_id;
    if (blk >= n_blocks) return;
    const int idx = (blk << 5) + lane;
    const float g = gate[idx];
    const float v = (g / (1.0f + expf(-g))) * up[idx];
    wave32_emit_q8_1_reg(v, lane, &out_q8_1[blk]);
}

// Fused Q8_0 KV projection (attn_k + attn_v in 1 launch, 4 waves/row split-K).
__global__ __launch_bounds__(128) void matmul_quant_q8_1_kv_q8_0_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  wk,
    const uint8_t* __restrict__  wv,
    float* __restrict__          yk,
    float* __restrict__          yv,
    int32_t                      kv_dim,
    int32_t                      k
) {
    const bool is_v = (blockIdx.x >= static_cast<unsigned int>(kv_dim));
    const int row = is_v ? (static_cast<int>(blockIdx.x) - kv_dim) : static_cast<int>(blockIdx.x);
    const uint8_t* w = is_v ? wv : wk;
    float* y = is_v ? yv : yk;

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int n_blocks = k >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int sub_blk = wave_id * 4 + (lane >> 3);
    const int sub_q   = lane & 7;

    float acc = 0.0f;
    for (int ib = sub_blk; ib < n_blocks; ib += 16) {
        const uint8_t* b = wr + static_cast<size_t>(ib) * 34;
        const int32_t w4 = static_cast<int32_t>(rd_u32(b + 2 + sub_q * 4));
        const int32_t dot = rdna4_sdot4(w4, xq[ib].q[sub_q], 0);
        acc = fmaf(rd_f16(b) * xq[ib].d, static_cast<float>(dot), acc);
    }
    acc = wave32_reduce_sum_q(acc);
    __shared__ float s_wave[4];
    if (lane == 0) s_wave[wave_id] = acc;
    LDS_BARRIER();
    if (threadIdx.x == 0) {
        y[row] = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
    }
}

__global__ __launch_bounds__(64) void glimmer_qk_norm_rope_kv_dev_kernel(
    float* __restrict__       q,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__       k_cache,
    float* __restrict__       v_cache,
    const int32_t* __restrict__ d_pos,
    int32_t                   n_heads,
    int32_t                   n_kv_heads,
    int32_t                   head_dim,
    int32_t                   is_swa,
    float                     freq_base,
    float                     eps
) {
    const int tid = threadIdx.x; // 0 .. head_dim/2 - 1 (64 threads for head_dim=128)
    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    const int h = blockIdx.x;
    const bool is_q = (h < n_heads);
    const int pos = *d_pos;
    const int i0 = 2 * tid;
    const int i1 = i0 + 1;

    float x0, x1;
    if (is_q) {
        const int off = h * head_dim;
        x0 = q[off + i0];
        x1 = q[off + i1];
    } else {
        const int kh = h - n_heads;
        const int off = kh * head_dim;
        x0 = k_in[off + i0];
        x1 = k_in[off + i1];
    }

    float ss = fmaf(x0, x0, x1 * x1);
    ss = wave32_reduce_sum_q(ss);
    __shared__ float s_w[2];
    if (lane == 0) s_w[wave_id] = ss;
    LDS_BARRIER();
    const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + eps);

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (is_swa) {
        const float freq = powf(freq_base, -static_cast<float>(i0) / static_cast<float>(head_dim));
        const float theta = static_cast<float>(pos) * freq;
        float s_val, c_val;
        sincosf(theta, &s_val, &c_val);
        const float r0 = x0 * c_val - x1 * s_val;
        const float r1 = x0 * s_val + x1 * c_val;
        x0 = r0;
        x1 = r1;
    }

    if (is_q) {
        const int off = h * head_dim;
        q[off + i0] = x0;
        q[off + i1] = x1;
    } else {
        const int kh = h - n_heads;
        const int kv_dim = n_kv_heads * head_dim;
        const int dst_off = pos * kv_dim + kh * head_dim;
        const int src_off = kh * head_dim;
        k_cache[dst_off + i0] = x0;
        k_cache[dst_off + i1] = x1;
        v_cache[dst_off + i0] = v_in[src_off + i0];
        v_cache[dst_off + i1] = v_in[src_off + i1];
    }
}

int32_t my_hip_post_norm_add_rms_norm_eps_q8_1_f32(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    uint8_t*     out_q8_1,
    int32_t      dim,
    float        post_eps,
    float        next_eps,
    void*        stream
) {
    if (dim <= 0 || (dim & 31) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    if (dim == 6656) {
        hipLaunchKernelGGL(
            post_norm_add_rms_norm_eps_q8_1_6656_kernel,
            dim3(1), dim3(1024), 0, static_cast<hipStream_t>(stream),
            x, delta, post_weight, next_weight, reinterpret_cast<Q81Block*>(out_q8_1),
            post_eps, next_eps
        );
    } else {
        hipLaunchKernelGGL(
            post_norm_add_rms_norm_eps_q8_1_kernel,
            dim3(1), dim3(256), 0, static_cast<hipStream_t>(stream),
            x, delta, post_weight, next_weight, reinterpret_cast<Q81Block*>(out_q8_1),
            dim, post_eps, next_eps
        );
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_quant_q8_1_kv_q8_0_f32(
    const uint8_t* x_q8_1,
    const uint8_t* wk,
    const uint8_t* wv,
    float*         yk,
    float*         yv,
    int32_t        kv_dim,
    int32_t        k,
    void*          stream
) {
    if (kv_dim <= 0 || k <= 0 || (k & 31) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        matmul_quant_q8_1_kv_q8_0_kernel,
        dim3(2 * kv_dim), dim3(128), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const Q81Block*>(x_q8_1), wk, wv, yk, yv, kv_dim, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_sigmoid_elem_gate_q8_1_f32(
    const float* attn_out,
    const float* gate,
    uint8_t*     out_q8_1,
    int32_t      n,
    void*        stream
) {
    if (n <= 0 || (n & 31) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int n_blocks = n >> 5;
    hipLaunchKernelGGL(
        sigmoid_elem_gate_q8_1_kernel,
        dim3((n_blocks + 3) / 4), dim3(128), 0, static_cast<hipStream_t>(stream),
        attn_out, gate, reinterpret_cast<Q81Block*>(out_q8_1), n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_swiglu_q8_1_f32(
    const float* gate,
    const float* up,
    uint8_t*     out_q8_1,
    int32_t      n,
    void*        stream
) {
    if (n <= 0 || (n & 31) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int n_blocks = n >> 5;
    hipLaunchKernelGGL(
        swiglu_q8_1_kernel,
        dim3((n_blocks + 3) / 4), dim3(128), 0, static_cast<hipStream_t>(stream),
        gate, up, reinterpret_cast<Q81Block*>(out_q8_1), n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_glimmer_qk_norm_rope_kv_dev_f32(
    float*         q,
    const float*   k_in,
    const float*   v_in,
    const float*   q_norm,
    const float*   k_norm,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        is_swa,
    float          freq_base,
    float          eps,
    void*          stream
) {
    if (head_dim != 128) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_qk_norm_rope_kv_dev_kernel,
        dim3(n_heads + n_kv_heads), dim3(64), 0, static_cast<hipStream_t>(stream),
        q, k_in, v_in, q_norm, k_norm, k_cache, v_cache, d_pos,
        n_heads, n_kv_heads, head_dim, is_swa, freq_base, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

// ============================================================================
// Fused Multi-Type QKVG & FFN-Gate-Up-SwiGLU-Q8_1 Kernels (Uniform-QT Dispatch)
// ============================================================================

__device__ __forceinline__ void load_lut_for_qt_256(
    int32_t   qt,
    uint64_t* s_lut64,
    uint32_t* s_xor,
    uint32_t* s_add,
    uint8_t*  s_ksigns,
    int8_t*   s_iq4nl
) {
    const int tid = threadIdx.x;
    if (tid < 16) {
        s_xor[tid] = kSignXor4[tid];
        s_add[tid] = kSignAdd4[tid];
    }
    uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_lut64);
    int32_t*  s_i32 = reinterpret_cast<int32_t*>(s_lut64);
    switch (qt) {
        case QT_Q2_0:
            s_i32[tid] = pack_i8x4(
                ((tid >> 0) & 3) - 1, ((tid >> 2) & 3) - 1,
                ((tid >> 4) & 3) - 1, ((tid >> 6) & 3) - 1);
            break;
        case QT_IQ3_XXS:
            s_u32[tid] = iq3xxs_grid[tid];
            if (tid < 128) s_ksigns[tid] = ksigns_iq2xs[tid];
            break;
        case QT_IQ3_S:
            s_u32[tid] = iq3s_grid[tid];
            s_u32[tid + 256] = iq3s_grid[tid + 256];
            break;
        case QT_IQ2_XXS:
            s_lut64[tid] = iq2xxs_grid[tid];
            if (tid < 128) s_ksigns[tid] = ksigns_iq2xs[tid];
            break;
        case QT_IQ2_XS:
            s_lut64[tid] = iq2xs_grid[tid];
            s_lut64[tid + 256] = iq2xs_grid[tid + 256];
            if (tid < 128) s_ksigns[tid] = ksigns_iq2xs[tid];
            break;
        case QT_IQ2_S:
            for (int i = tid; i < 1024; i += 256) s_lut64[i] = iq2s_grid[i];
            break;
        case QT_IQ4_XS:
            if (tid < 16) s_iq4nl[tid] = kvalues_iq4nl[tid];
            break;
        default:
            break;
    }
}

__device__ __forceinline__ float eval_row_q8_1_uniform(
    int32_t                      qt,
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w,
    int32_t                      row,
    int32_t                      k,
    int                          lane,
    const uint64_t*              s_lut64,
    const uint32_t*              s_xor,
    const uint32_t*              s_add,
    const uint8_t*               s_ksigns,
    const int8_t*                s_iq4nl
) {
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(s_lut64);
    const int32_t*  s_i32 = reinterpret_cast<const int32_t*>(s_lut64);
    float acc = 0.0f;

    if (qt == QT_Q8_0) {
        const int n_blocks = k >> 5;
        const uint8_t* wr = w + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 34;
        const int sub_blk = lane >> 3;
        const int sub_q   = lane & 7;
        for (int ib = sub_blk; ib < n_blocks; ib += 4) {
            const uint8_t* b = wr + static_cast<size_t>(ib) * 34;
            const int32_t w4 = static_cast<int32_t>(rd_u32(b + 2 + sub_q * 4));
            const int32_t dot = rdna4_sdot4(w4, xq[ib].q[sub_q], 0);
            acc = fmaf(rd_f16(b) * xq[ib].d, static_cast<float>(dot), acc);
        }
        return wave32_reduce_sum_q(acc);
    }
    if (qt == QT_Q2_0) {
        const int n_blocks = k >> 6;
        const uint8_t* wr = w + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 18;
        const int sub_blk = lane >> 4;
        const int sub_q   = lane & 15;
        for (int ib = sub_blk; ib < n_blocks; ib += 2) {
            const uint8_t* b = wr + static_cast<size_t>(ib) * 18;
            const Q81Block& qx = xq[ib * 2 + (sub_q >> 3)];
            const int32_t w4 = s_i32[b[2 + sub_q]];
            const int32_t dot = rdna4_sdot4(w4, qx.q[sub_q & 7], 0);
            acc = fmaf(rd_f16(b) * qx.d, static_cast<float>(dot), acc);
        }
        return wave32_reduce_sum_q(acc);
    }

    const int n_blocks = k >> 8;
    const int blk_bytes = quant_block_bytes(qt);
    const uint8_t* wr = w + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * blk_bytes;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;

    const int sb_off  = lane >> 3;
    const int sb_ib32 = lane & 7;

    switch (qt) {
        case QT_IQ3_S:
            for (int ib = sb_off; ib < n_blocks; ib += 4)
                acc += dot_sb32_q8_1<QT_IQ3_S>(wr + static_cast<size_t>(ib) * 110, sb_ib32, xq[ib * 8 + sb_ib32], s_u32, s_lut64, s_xor, s_add, s_ksigns, s_iq4nl);
            break;
        case QT_IQ3_XXS:
            for (int ib = sb_off; ib < n_blocks; ib += 4)
                acc += dot_sb32_q8_1<QT_IQ3_XXS>(wr + static_cast<size_t>(ib) * 98, sb_ib32, xq[ib * 8 + sb_ib32], s_u32, s_lut64, s_xor, s_add, s_ksigns, s_iq4nl);
            break;
        case QT_IQ2_S:
            for (int ib = sb_off; ib < n_blocks; ib += 4)
                acc += dot_sb32_q8_1<QT_IQ2_S>(wr + static_cast<size_t>(ib) * 82, sb_ib32, xq[ib * 8 + sb_ib32], s_u32, s_lut64, s_xor, s_add, s_ksigns, s_iq4nl);
            break;
        case QT_IQ2_XS:
            for (int ib = sb_off; ib < n_blocks; ib += 4)
                acc += dot_sb32_q8_1<QT_IQ2_XS>(wr + static_cast<size_t>(ib) * 74, sb_ib32, xq[ib * 8 + sb_ib32], s_u32, s_lut64, s_xor, s_add, s_ksigns, s_iq4nl);
            break;
        case QT_IQ2_XXS:
            for (int ib = sb_off; ib < n_blocks; ib += 4)
                acc += dot_sb32_q8_1<QT_IQ2_XXS>(wr + static_cast<size_t>(ib) * 66, sb_ib32, xq[ib * 8 + sb_ib32], s_u32, s_lut64, s_xor, s_add, s_ksigns, s_iq4nl);
            break;
        case QT_IQ1_S:
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 50;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const float d = rd_f16(b);
                const uint16_t qh = rd_u16(b + 34 + 2 * ib32);
                const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
                const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
                    | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
                const uint64_t g64 = iq1s_grid[gidx];
                int32_t dot = rdna4_sdot4(static_cast<int32_t>(g64 >> 32), x01.y, rdna4_sdot4(static_cast<int32_t>(g64), x01.x, 0));
                int32_t sx8 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0));
                acc = fmaf(dl * qx.d, fmaf(delta, static_cast<float>(sx8), static_cast<float>(dot)), acc);
            }
            break;
        case QT_IQ1_M:
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 56;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const uint16_t sc0 = rd_u16(b + 48), sc1 = rd_u16(b + 50), sc2 = rd_u16(b + 52), sc3 = rd_u16(b + 54);
                const uint16_t s16 = static_cast<uint16_t>(
                    (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                __half dh; __builtin_memcpy(&dh, &s16, 2);
                const float d = __half2float(dh);
                const uint16_t scv = rd_u16(b + 48 + 2 * (ib32 >> 1));
                const int sh = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
                const float dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
                const uint8_t qh_b = b[32 + 2 * ib32 + (l >> 1)];
                const int qh_sh = 4 * (l & 1);
                const uint32_t gidx = static_cast<uint32_t>(b[4 * ib32 + l])
                    | (static_cast<uint32_t>((qh_b >> qh_sh) & 7) << 8);
                const float delta = ((qh_b >> qh_sh) & 8) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
                const uint64_t g64 = iq1s_grid[gidx];
                int32_t dot = rdna4_sdot4(static_cast<int32_t>(g64 >> 32), x01.y, rdna4_sdot4(static_cast<int32_t>(g64), x01.x, 0));
                int32_t sx8 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0));
                acc = fmaf(dl * qx.d, fmaf(delta, static_cast<float>(sx8), static_cast<float>(dot)), acc);
            }
            break;
        case QT_IQ4_XS:
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 136;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const float d = rd_f16(b);
                const uint16_t sh = rd_u16(b + 2);
                const int ls = ((b[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (((sh >> (2 * ib32)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qs = b + 8 + 16 * ib32 + 8 * (l & 1);
                const int hi = (l >= 2) ? 4 : 0;
                const uint32_t p0 = rd_u32(qs) >> hi;
                const uint32_t p1 = rd_u32(qs + 4) >> hi;
                const int32_t w0 = pack_i8x4(
                    s_iq4nl[(p0 >>  0) & 15], s_iq4nl[(p0 >>  8) & 15],
                    s_iq4nl[(p0 >> 16) & 15], s_iq4nl[(p0 >> 24) & 15]);
                const int32_t w1 = pack_i8x4(
                    s_iq4nl[(p1 >>  0) & 15], s_iq4nl[(p1 >>  8) & 15],
                    s_iq4nl[(p1 >> 16) & 15], s_iq4nl[(p1 >> 24) & 15]);
                int32_t dot = rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0));
                acc = fmaf(dl * qx.d, static_cast<float>(dot), acc);
            }
            break;
        case QT_Q4_K: {
            const int j64 = lane >> 3, is_hi = (lane >> 2) & 1, hi = is_hi ? 4 : 0;
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 144;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const float d = rd_f16(b), mn = rd_f16(b + 2);
                uint8_t s_u8, m_u8;
                get_scale_min_k4(2 * j64 + is_hi, b + 4, s_u8, m_u8);
                const uint8_t* q = b + 16 + 32 * j64 + 8 * l;
                const int32_t w0 = static_cast<int32_t>((rd_u32(q)     >> hi) & 0x0F0F0F0Fu);
                const int32_t w1 = static_cast<int32_t>((rd_u32(q + 4) >> hi) & 0x0F0F0F0Fu);
                int32_t dot = rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0));
                acc = fmaf(d * static_cast<float>(s_u8) * qx.d, static_cast<float>(dot), acc);
                if (l == 0) acc = fmaf(-mn * static_cast<float>(m_u8), qx.s, acc);
            }
            break;
        }
        case QT_Q2_K: {
            const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
            const int shift = 2 * j;
            const int sc_off = n128 * 8 + j * 2 + half16;
            const int q_off = 16 + n128 * 32 + half16 * 16 + sub8 * 8;
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 84;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const uint8_t sc = b[sc_off];
                const float dl = rd_f16(b + 80) * static_cast<float>(sc & 0xF);
                const float ml = rd_f16(b + 82) * static_cast<float>(sc >> 4);
                const int32_t w0 = static_cast<int32_t>((rd_u32(b + q_off)     >> shift) & 0x03030303u);
                const int32_t w1 = static_cast<int32_t>((rd_u32(b + q_off + 4) >> shift) & 0x03030303u);
                int32_t dot = rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0));
                int32_t sx8 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0));
                acc = fmaf(qx.d, fmaf(dl, static_cast<float>(dot), -ml * static_cast<float>(sx8)), acc);
            }
            break;
        }
        case QT_Q3_K: {
            const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
            const int is = n128 * 8 + j * 2 + half16;
            const int shift = 2 * j, h_shift = n128 * 4 + j;
            const int q_off = 32 + n128 * 32 + half16 * 16 + sub8 * 8;
            const int hm_off = half16 * 16 + sub8 * 8;
            const int sc_lo_off = (is < 8) ? (96 + is) : (96 + is - 8);
            const int sc_lo_sh  = (is < 8) ? 0 : 4;
            const int sc_hi_off = 104 + (is & 3);
            const int sc_hi_sh  = 2 * (is >> 2);
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 110;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const int32_t sx8_4 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0)) << 2;
                const uint8_t sc_lo = (b[sc_lo_off] >> sc_lo_sh) & 0x0Fu;
                const uint8_t sc_hi = (b[sc_hi_off] >> sc_hi_sh) & 0x03u;
                const float dl = rd_f16(b + 108) * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
                const uint32_t h0 = ((rd_u32(b + hm_off)     >> h_shift) & 0x01010101u) << 2;
                const uint32_t h1 = ((rd_u32(b + hm_off + 4) >> h_shift) & 0x01010101u) << 2;
                const int32_t w0 = static_cast<int32_t>(((rd_u32(b + q_off)     >> shift) & 0x03030303u) | h0);
                const int32_t w1 = static_cast<int32_t>(((rd_u32(b + q_off + 4) >> shift) & 0x03030303u) | h1);
                int32_t dot = rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0)) - sx8_4;
                acc = fmaf(dl * qx.d, static_cast<float>(dot), acc);
            }
            break;
        }
        case QT_RP2_IQ1:
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 100;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const uint16_t q16 = rd_u16(b + lane * 2);
                const int32_t w0 = static_cast<int32_t>(
                    ((q16 >> 0) & 3u) | (((q16 >> 2) & 3u) << 8) | (((q16 >> 4) & 3u) << 16) | (((q16 >> 6) & 3u) << 24));
                const int32_t w1 = static_cast<int32_t>(
                    ((q16 >> 8) & 3u) | (((q16 >> 10) & 3u) << 8) | (((q16 >> 12) & 3u) << 16) | (((q16 >> 14) & 3u) << 24));
                const int32_t dot = rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0));
                const int32_t sx8 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0));
                const float dl = rd_f16(b + 64 + (lane >> 1) * 2);
                const float delta_m1 = ((rd_u32(b + 96) >> lane) & 1u) ? (-SWIK_IQ1S_DELTA - 1.0f) : (SWIK_IQ1S_DELTA - 1.0f);
                acc = fmaf(dl * qx.d, fmaf(delta_m1, static_cast<float>(sx8), static_cast<float>(dot)), acc);
            }
            break;
        case QT_RP3_Q3K:
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 116;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const uint32_t bits24 = rd_u32(b + lane * 3);
                const int32_t w0 = static_cast<int32_t>(
                    (bits24 & 7u) | (((bits24 >> 3) & 7u) << 8) | (((bits24 >> 6) & 7u) << 16) | (((bits24 >> 9) & 7u) << 24));
                const int32_t w1 = static_cast<int32_t>(
                    ((bits24 >> 12) & 7u) | (((bits24 >> 15) & 7u) << 8) | (((bits24 >> 18) & 7u) << 16) | (((bits24 >> 21) & 7u) << 24));
                const int32_t sx8 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0));
                const int32_t dot = rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0)) - (sx8 << 2);
                const float dl = rd_f16(b + 112) * static_cast<float>(static_cast<int8_t>(b[96 + (lane >> 1)]));
                acc = fmaf(dl * qx.d, static_cast<float>(dot), acc);
            }
            break;
        case QT_RP3_IQ2: {
            constexpr uint64_t kIq2Lut64 = 0x00002B1908F8E7D5ULL;
            for (int ib = 0; ib < n_blocks; ++ib) {
                const uint8_t* b = wr + static_cast<size_t>(ib) * 116;
                const Q81Block& qx = xq[ib * 8 + ib32];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                const uint32_t bits24 = rd_u32(b + lane * 3);
                const int32_t w0 = static_cast<int32_t>(
                    ((kIq2Lut64 >> ((bits24 & 7u) * 8)) & 0xFFu)
                    | (((kIq2Lut64 >> (((bits24 >> 3) & 7u) * 8)) & 0xFFu) << 8)
                    | (((kIq2Lut64 >> (((bits24 >> 6) & 7u) * 8)) & 0xFFu) << 16)
                    | (((kIq2Lut64 >> (((bits24 >> 9) & 7u) * 8)) & 0xFFu) << 24));
                const int32_t w1 = static_cast<int32_t>(
                    ((kIq2Lut64 >> (((bits24 >> 12) & 7u) * 8)) & 0xFFu)
                    | (((kIq2Lut64 >> (((bits24 >> 15) & 7u) * 8)) & 0xFFu) << 8)
                    | (((kIq2Lut64 >> (((bits24 >> 18) & 7u) * 8)) & 0xFFu) << 16)
                    | (((kIq2Lut64 >> (((bits24 >> 21) & 7u) * 8)) & 0xFFu) << 24));
                const int32_t dot = rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0));
                const float dl = rd_f16(b + 112) * (0.5f + static_cast<float>(b[96 + (lane >> 1)])) * 0.25f;
                acc = fmaf(dl * qx.d, static_cast<float>(dot), acc);
            }
            break;
        }
        default:
            break;
    }
    return wave32_reduce_sum_q(acc);
}

// Single-launch fused Q + K + V + Gate GEMV (all 4 projections run concurrently on GPU!).
__global__ __launch_bounds__(256, 4) void glimmer_gemv_qkvg_q8_1_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  wq, int32_t qt_q, int32_t n_q, float* __restrict__ yq,
    const uint8_t* __restrict__  wk, int32_t qt_k, int32_t n_k, float* __restrict__ yk,
    const uint8_t* __restrict__  wv, int32_t qt_v, int32_t n_v, float* __restrict__ yv,
    const uint8_t* __restrict__  wg, int32_t qt_g, int32_t n_g, float* __restrict__ yg,
    int32_t                      k
) {
    __shared__ uint64_t s_lut64[1024];
    __shared__ uint32_t s_xor[16];
    __shared__ uint32_t s_add[16];
    __shared__ uint8_t  s_ksigns[128];
    __shared__ int8_t   s_iq4nl[16];

    const int wg_q = (n_q + 7) >> 3;
    const int wg_k = (n_k + 7) >> 3;
    const int wg_v = (n_v + 7) >> 3;
    int bid = static_cast<int>(blockIdx.x);

    const uint8_t* w;
    float* y;
    int32_t qt, n;
    if (bid < wg_q) {
        w = wq; y = yq; qt = qt_q; n = n_q;
    } else if (bid < wg_q + wg_k) {
        bid -= wg_q; w = wk; y = yk; qt = qt_k; n = n_k;
    } else if (bid < wg_q + wg_k + wg_v) {
        bid -= (wg_q + wg_k); w = wv; y = yv; qt = qt_v; n = n_v;
    } else {
        bid -= (wg_q + wg_k + wg_v); w = wg; y = yg; qt = qt_g; n = n_g;
    }

    load_lut_for_qt_256(qt, s_lut64, s_xor, s_add, s_ksigns, s_iq4nl);
    LDS_BARRIER();

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = bid * 8 + wave_id;
    if (row >= n) return;

    const float val = eval_row_q8_1_uniform(qt, xq, w, row, k, lane, s_lut64, s_xor, s_add, s_ksigns, s_iq4nl);
    if (lane == 0) y[row] = val;
}

} // extern "C"

// Shared single-superblock (256-elem) Q8_1 dot helper for FFN Gate+Up & Up+SwiGLU kernels.
template <int QT>
__device__ __forceinline__ float dot_superblock256_q8_1(
    const uint8_t* b,
    int            lane,
    int            ib32,
    int            l,
    int32_t        x0,
    int32_t        x1,
    float          xd,
    float          xs,
    int32_t        sx8_pre,
    const uint32_t* s_u32_lut,
    const uint64_t* s_u64_lut,
    const uint32_t* s_xor,
    const uint32_t* s_add,
    const uint8_t*  s_ksigns,
    const int8_t*   s_iq4nl
) {
    if constexpr (QT == QT_IQ3_S) {
        const float d = rd_f16(b);
        const uint8_t sc = b[106 + (ib32 >> 1)];
        const float db = d * static_cast<float>(1 + 2 * ((ib32 & 1) ? (sc >> 4) : (sc & 15)));
        const uint8_t qh = b[66 + ib32];
        const uint8_t sg = b[74 + 4 * ib32 + l];
        const uint16_t qs2 = rd_u16(b + 2 + 8 * ib32 + 2 * l);
        const uint32_t g1 = s_u32_lut[(qs2 & 0xFFu) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = s_u32_lut[(qs2 >> 8)    | ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u)];
        const int32_t w0 = static_cast<int32_t>((g1 ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
        const int32_t w1 = static_cast<int32_t>((g2 ^ s_xor[sg >> 4])  + s_add[sg >> 4]);
        return (db * xd) * static_cast<float>(rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)));
    } else if constexpr (QT == QT_IQ3_XXS) {
        const float d = rd_f16(b);
        const uint32_t aux32 = rd_u32(b + 66 + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint8_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
        const uint16_t qs2 = rd_u16(b + 2 + 8 * ib32 + 2 * l);
        const int32_t w0 = static_cast<int32_t>((s_u32_lut[qs2 & 0xFFu] ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
        const int32_t w1 = static_cast<int32_t>((s_u32_lut[qs2 >> 8]    ^ s_xor[sg >> 4])  + s_add[sg >> 4]);
        return (db * xd) * static_cast<float>(rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)));
    } else if constexpr (QT == QT_IQ2_S) {
        const float d = rd_f16(b);
        const uint8_t sc = b[74 + ib32];
        const float dl = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
        const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
            | ((static_cast<uint32_t>(b[66 + ib32]) << (8 - 2 * l)) & 0x300u);
        const uint64_t g64 = s_u64_lut[gidx];
        const uint8_t sg = b[34 + 4 * ib32 + l];
        const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
        const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
        return (dl * xd) * static_cast<float>(rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)));
    } else if constexpr (QT == QT_IQ2_XS) {
        const float d = rd_f16(b);
        const uint8_t sc = b[66 + ib32];
        const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
        const uint16_t q = rd_u16(b + 2 + 2 * lane);
        const uint64_t g64 = s_u64_lut[q & 511u];
        const uint8_t sg = s_ksigns[q >> 9];
        const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
        const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
        return (db * xd) * static_cast<float>(rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)));
    } else if constexpr (QT == QT_IQ2_XXS) {
        const float d = rd_f16(b);
        const uint32_t aux0 = rd_u32(b + 2 + 8 * ib32);
        const uint32_t aux1 = rd_u32(b + 2 + 8 * ib32 + 4);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        const uint64_t g64 = s_u64_lut[(aux0 >> (8 * l)) & 0xFFu];
        const uint8_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
        const int32_t w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
        const int32_t w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
        return (db * xd) * static_cast<float>(rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)));
    } else if constexpr (QT == QT_IQ1_S) {
        const float d = rd_f16(b);
        const uint16_t qh = rd_u16(b + 34 + 2 * ib32);
        const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
        const float delta = (qh & 0x8000u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
        const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
            | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
        const uint64_t g64 = iq1s_grid[gidx];
        const int32_t dot = rdna4_sdot4(static_cast<int32_t>(g64 >> 32), x1, rdna4_sdot4(static_cast<int32_t>(g64), x0, 0));
        return (dl * xd) * fmaf(delta, static_cast<float>(sx8_pre), static_cast<float>(dot));
    } else if constexpr (QT == QT_IQ1_M) {
        const uint16_t sc0 = rd_u16(b + 48), sc1 = rd_u16(b + 50), sc2 = rd_u16(b + 52), sc3 = rd_u16(b + 54);
        const uint16_t s16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        __half dh; __builtin_memcpy(&dh, &s16, 2);
        const float d = __half2float(dh);
        const uint16_t scv = rd_u16(b + 48 + 2 * (ib32 >> 1));
        const int sh = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
        const float dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
        const uint8_t qh_b = b[32 + 2 * ib32 + (l >> 1)];
        const int qh_sh = 4 * (l & 1);
        const uint32_t gidx = static_cast<uint32_t>(b[4 * ib32 + l]) | (static_cast<uint32_t>((qh_b >> qh_sh) & 7) << 8);
        const float delta = ((qh_b >> qh_sh) & 8) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
        const uint64_t g64 = iq1s_grid[gidx];
        const int32_t dot = rdna4_sdot4(static_cast<int32_t>(g64 >> 32), x1, rdna4_sdot4(static_cast<int32_t>(g64), x0, 0));
        return (dl * xd) * fmaf(delta, static_cast<float>(sx8_pre), static_cast<float>(dot));
    } else if constexpr (QT == QT_IQ4_XS) {
        const float d = rd_f16(b);
        const uint16_t sh = rd_u16(b + 2);
        const int ls = ((b[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (((sh >> (2 * ib32)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib32 + 8 * (l & 1);
        const int hi = (l >= 2) ? 4 : 0;
        const uint32_t p0 = rd_u32(qs) >> hi, p1 = rd_u32(qs + 4) >> hi;
        const int32_t w0 = pack_i8x4(s_iq4nl[(p0>>0)&15], s_iq4nl[(p0>>8)&15], s_iq4nl[(p0>>16)&15], s_iq4nl[(p0>>24)&15]);
        const int32_t w1 = pack_i8x4(s_iq4nl[(p1>>0)&15], s_iq4nl[(p1>>8)&15], s_iq4nl[(p1>>16)&15], s_iq4nl[(p1>>24)&15]);
        return (dl * xd) * static_cast<float>(rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)));
    } else if constexpr (QT == QT_Q4_K) {
        const int j64 = lane >> 3, is_hi = (lane >> 2) & 1, hi = is_hi ? 4 : 0;
        const float d = rd_f16(b), mn = rd_f16(b + 2);
        uint8_t s_u8, m_u8;
        get_scale_min_k4(2 * j64 + is_hi, b + 4, s_u8, m_u8);
        const uint8_t* q = b + 16 + 32 * j64 + 8 * l;
        const int32_t w0 = static_cast<int32_t>((rd_u32(q)     >> hi) & 0x0F0F0F0Fu);
        const int32_t w1 = static_cast<int32_t>((rd_u32(q + 4) >> hi) & 0x0F0F0F0Fu);
        float res = (d * static_cast<float>(s_u8) * xd) * static_cast<float>(rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)));
        if (l == 0) res = fmaf(-mn * static_cast<float>(m_u8), xs, res);
        return res;
    } else if constexpr (QT == QT_Q2_K) {
        const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
        const uint8_t sc = b[n128 * 8 + j * 2 + half16];
        const float dl = rd_f16(b + 80) * static_cast<float>(sc & 0xF);
        const float ml = rd_f16(b + 82) * static_cast<float>(sc >> 4);
        const int shift = 2 * j;
        const uint8_t* q = b + 16 + n128 * 32 + half16 * 16 + sub8 * 8;
        const int32_t w0 = static_cast<int32_t>((rd_u32(q)     >> shift) & 0x03030303u);
        const int32_t w1 = static_cast<int32_t>((rd_u32(q + 4) >> shift) & 0x03030303u);
        const int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
        return xd * fmaf(dl, static_cast<float>(dot), -ml * static_cast<float>(sx8_pre));
    } else if constexpr (QT == QT_Q3_K) {
        const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
        const int is = n128 * 8 + j * 2 + half16;
        const uint8_t sc_lo = (is < 8) ? (b[96 + is] & 0x0Fu) : ((b[96 + (is - 8)] >> 4) & 0x0Fu);
        const uint8_t sc_hi = (b[104 + (is & 3)] >> (2 * (is >> 2))) & 0x03u;
        const float dl = rd_f16(b + 108) * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
        const int shift = 2 * j, h_shift = n128 * 4 + j;
        const uint8_t* q  = b + 32 + n128 * 32 + half16 * 16 + sub8 * 8;
        const uint8_t* hm = b + half16 * 16 + sub8 * 8;
        const uint32_t h0 = ((rd_u32(hm)     >> h_shift) & 0x01010101u) << 2;
        const uint32_t h1 = ((rd_u32(hm + 4) >> h_shift) & 0x01010101u) << 2;
        const int32_t w0 = static_cast<int32_t>(((rd_u32(q)     >> shift) & 0x03030303u) | h0);
        const int32_t w1 = static_cast<int32_t>(((rd_u32(q + 4) >> shift) & 0x03030303u) | h1);
        const int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)) - (sx8_pre << 2);
        return (dl * xd) * static_cast<float>(dot);
    } else if constexpr (QT == QT_RP2_IQ1) {
        const uint16_t q16 = rd_u16(b + lane * 2);
        const int32_t w0 = static_cast<int32_t>(
            ((q16 >> 0) & 3u) | (((q16 >> 2) & 3u) << 8) | (((q16 >> 4) & 3u) << 16) | (((q16 >> 6) & 3u) << 24));
        const int32_t w1 = static_cast<int32_t>(
            ((q16 >> 8) & 3u) | (((q16 >> 10) & 3u) << 8) | (((q16 >> 12) & 3u) << 16) | (((q16 >> 14) & 3u) << 24));
        const int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
        const float dl = rd_f16(b + 64 + (lane >> 1) * 2);
        const float delta_m1 = ((rd_u32(b + 96) >> lane) & 1u) ? (-SWIK_IQ1S_DELTA - 1.0f) : (SWIK_IQ1S_DELTA - 1.0f);
        return (dl * xd) * fmaf(delta_m1, static_cast<float>(sx8_pre), static_cast<float>(dot));
    } else if constexpr (QT == QT_RP3_Q3K) {
        const uint32_t bits24 = rd_u32(b + lane * 3);
        const int32_t w0 = static_cast<int32_t>(
            (bits24 & 7u) | (((bits24 >> 3) & 7u) << 8) | (((bits24 >> 6) & 7u) << 16) | (((bits24 >> 9) & 7u) << 24));
        const int32_t w1 = static_cast<int32_t>(
            ((bits24 >> 12) & 7u) | (((bits24 >> 15) & 7u) << 8) | (((bits24 >> 18) & 7u) << 16) | (((bits24 >> 21) & 7u) << 24));
        const int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0)) - (sx8_pre << 2);
        const float dl = rd_f16(b + 112) * static_cast<float>(static_cast<int8_t>(b[96 + (lane >> 1)]));
        return (dl * xd) * static_cast<float>(dot);
    } else if constexpr (QT == QT_RP3_IQ2) {
        constexpr uint64_t kIq2Lut64 = 0x00002B1908F8E7D5ULL;
        const uint32_t bits24 = rd_u32(b + lane * 3);
        const int32_t w0 = static_cast<int32_t>(
            ((kIq2Lut64 >> ((bits24 & 7u) * 8)) & 0xFFu)
            | (((kIq2Lut64 >> (((bits24 >> 3) & 7u) * 8)) & 0xFFu) << 8)
            | (((kIq2Lut64 >> (((bits24 >> 6) & 7u) * 8)) & 0xFFu) << 16)
            | (((kIq2Lut64 >> (((bits24 >> 9) & 7u) * 8)) & 0xFFu) << 24));
        const int32_t w1 = static_cast<int32_t>(
            ((kIq2Lut64 >> (((bits24 >> 12) & 7u) * 8)) & 0xFFu)
            | (((kIq2Lut64 >> (((bits24 >> 15) & 7u) * 8)) & 0xFFu) << 8)
            | (((kIq2Lut64 >> (((bits24 >> 18) & 7u) * 8)) & 0xFFu) << 16)
            | (((kIq2Lut64 >> (((bits24 >> 21) & 7u) * 8)) & 0xFFu) << 24));
        const int32_t dot = rdna4_sdot4(w1, x1, rdna4_sdot4(w0, x0, 0));
        const float dl = rd_f16(b + 112) * (0.5f + static_cast<float>(b[96 + (lane >> 1)])) * 0.25f;
        return (dl * xd) * static_cast<float>(dot);
    }
    return 0.0f;
}

// Single-launch specialized per-QT FFN Gate + Up + SwiGLU (when qt_gate == qt_up).
// 8 waves/WG x 1 row/wave. Single ib loop reads xq ONCE for both w_gate and w_up!
template <int QT, int BLK_BYTES>
__global__ __launch_bounds__(256, 4) void matmul_quant_q8_1_ffn_homo_swiglu_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w_gate,
    const uint8_t* __restrict__  w_up,
    float* __restrict__          gate_tmp_f32,
    int32_t                      n_ff,
    int32_t                      k
) {
    constexpr bool kNeedsSign = (QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S);
    constexpr bool kNeedsLds  = (kNeedsSign || QT == QT_Q2_0 || QT == QT_IQ4_XS);
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == QT_IQ3_XXS || QT == QT_Q2_0) ? 256 : ((QT == QT_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == QT_IQ2_XXS) ? 256 : ((QT == QT_IQ2_XS) ? 512 : ((QT == QT_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == QT_IQ4_XS) ? 16 : 1];

    if constexpr (kNeedsSign) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4[threadIdx.x];
        }
    }
    if constexpr (QT == QT_Q2_0) {
        s_u32_lut[threadIdx.x] = static_cast<uint32_t>(pack_i8x4(
            ((threadIdx.x >> 0) & 3) - 1, ((threadIdx.x >> 2) & 3) - 1,
            ((threadIdx.x >> 4) & 3) - 1, ((threadIdx.x >> 6) & 3) - 1));
    } else if constexpr (QT == QT_IQ3_XXS) {
        s_u32_lut[threadIdx.x] = iq3xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ3_S) {
        s_u32_lut[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_u32_lut[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_XXS) {
        s_u64_lut[threadIdx.x] = iq2xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ2_XS) {
        s_u64_lut[threadIdx.x] = iq2xs_grid[threadIdx.x];
        s_u64_lut[threadIdx.x + 256] = iq2xs_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += 256) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) {
        if (threadIdx.x < 128) s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == QT_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    if constexpr (kNeedsLds) {
        LDS_BARRIER();
    }

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= n_ff) return;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int n_blocks = (QT == QT_Q2_0) ? (k >> 6) : ((QT == QT_Q8_0) ? (k >> 5) : (k >> 8));
    const size_t row_bytes = static_cast<size_t>(n_blocks) * BLK_BYTES;
    const uint8_t* wg_row = w_gate + static_cast<size_t>(row) * row_bytes;
    const uint8_t* wu_row = w_up   + static_cast<size_t>(row) * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if constexpr (QT == QT_Q2_0) {
        const int sub_blk = lane >> 4, sub_q = lane & 15;
        for (int ib = sub_blk; ib < n_blocks; ib += 2) {
            const Q81Block& qx = xq[ib * 2 + (sub_q >> 3)];
            const int32_t xq_v = qx.q[sub_q & 7];
            const float xd = qx.d;
            const uint8_t* bg = wg_row + static_cast<size_t>(ib) * 18;
            const uint8_t* bu = wu_row + static_cast<size_t>(ib) * 18;
            acc_g = fmaf(rd_f16(bg) * xd, static_cast<float>(rdna4_sdot4(static_cast<int32_t>(s_u32_lut[bg[2 + sub_q]]), xq_v, 0)), acc_g);
            acc_u = fmaf(rd_f16(bu) * xd, static_cast<float>(rdna4_sdot4(static_cast<int32_t>(s_u32_lut[bu[2 + sub_q]]), xq_v, 0)), acc_u);
        }
    } else if constexpr (QT == QT_Q8_0) {
        const int sub_blk = lane >> 3, sub_q = lane & 7;
        for (int ib = sub_blk; ib < n_blocks; ib += 4) {
            const int32_t xq_v = xq[ib].q[sub_q];
            const float xd = xq[ib].d;
            const uint8_t* bg = wg_row + static_cast<size_t>(ib) * 34;
            const uint8_t* bu = wu_row + static_cast<size_t>(ib) * 34;
            acc_g = fmaf(rd_f16(bg) * xd, static_cast<float>(rdna4_sdot4(static_cast<int32_t>(rd_u32(bg + 2 + sub_q * 4)), xq_v, 0)), acc_g);
            acc_u = fmaf(rd_f16(bu) * xd, static_cast<float>(rdna4_sdot4(static_cast<int32_t>(rd_u32(bu + 2 + sub_q * 4)), xq_v, 0)), acc_u);
        }
    } else if constexpr (QT == QT_IQ3_S || QT == QT_IQ3_XXS || QT == QT_IQ2_S || QT == QT_IQ2_XS || QT == QT_IQ2_XXS || QT == QT_IQ4_XS || QT == QT_Q4_K) {
        const int sb_off = lane >> 3;
        const int sb_ib32 = lane & 7;
        for (int ib = sb_off; ib < n_blocks; ib += 4) {
            const Q81Block& qx = xq[ib * 8 + sb_ib32];
            const uint8_t* bg = wg_row + static_cast<size_t>(ib) * BLK_BYTES;
            const uint8_t* bu = wu_row + static_cast<size_t>(ib) * BLK_BYTES;
            acc_g += dot_sb32_q8_1<QT>(bg, sb_ib32, qx, s_u32_lut, s_u64_lut, s_xor, s_add, s_ksigns, s_iq4nl);
            acc_u += dot_sb32_q8_1<QT>(bu, sb_ib32, qx, s_u32_lut, s_u64_lut, s_xor, s_add, s_ksigns, s_iq4nl);
        }
    } else {
        for (int ib = 0; ib < n_blocks; ++ib) {
            const Q81Block& qx = xq[ib * 8 + ib32];
            const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
            const float xd = qx.d;
            const float xs = (QT == QT_Q4_K && l == 0) ? qx.s : 0.0f;
            const int32_t sx8_pre = (QT == QT_Q2_K || QT == QT_Q3_K || QT == QT_IQ1_S || QT == QT_IQ1_M || QT == QT_RP2_IQ1 || QT == QT_RP3_Q3K)
                ? rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0))
                : 0;
            const uint8_t* bg = wg_row + static_cast<size_t>(ib) * BLK_BYTES;
            const uint8_t* bu = wu_row + static_cast<size_t>(ib) * BLK_BYTES;
            acc_g += dot_superblock256_q8_1<QT>(bg, lane, ib32, l, x01.x, x01.y, xd, xs, sx8_pre, s_u32_lut, s_u64_lut, s_xor, s_add, s_ksigns, s_iq4nl);
            acc_u += dot_superblock256_q8_1<QT>(bu, lane, ib32, l, x01.x, x01.y, xd, xs, sx8_pre, s_u32_lut, s_u64_lut, s_xor, s_add, s_ksigns, s_iq4nl);
        }
    }

    const float g = wave32_reduce_sum_q(acc_g);
    const float u = wave32_reduce_sum_q(acc_u);
    if (lane == 0) {
        gate_tmp_f32[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// Pass 2 specialized per-QT FFN Up + SwiGLU(gate_in_l2) (when qt_gate != qt_up).
template <int QT, int BLK_BYTES>
__global__ __launch_bounds__(256, 4) void matmul_quant_q8_1_ffn_up_swiglu_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w_up,
    float* __restrict__          gate_f32,
    int32_t                      n_ff,
    int32_t                      k
) {
    constexpr bool kNeedsSign = (QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S);
    constexpr bool kNeedsLds  = (kNeedsSign || QT == QT_Q2_0 || QT == QT_IQ4_XS);
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == QT_IQ3_XXS || QT == QT_Q2_0) ? 256 : ((QT == QT_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == QT_IQ2_XXS) ? 256 : ((QT == QT_IQ2_XS) ? 512 : ((QT == QT_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == QT_IQ4_XS) ? 16 : 1];

    if constexpr (kNeedsSign) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4[threadIdx.x];
        }
    }
    if constexpr (QT == QT_Q2_0) {
        s_u32_lut[threadIdx.x] = static_cast<uint32_t>(pack_i8x4(
            ((threadIdx.x >> 0) & 3) - 1, ((threadIdx.x >> 2) & 3) - 1,
            ((threadIdx.x >> 4) & 3) - 1, ((threadIdx.x >> 6) & 3) - 1));
    } else if constexpr (QT == QT_IQ3_XXS) {
        s_u32_lut[threadIdx.x] = iq3xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ3_S) {
        s_u32_lut[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_u32_lut[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_XXS) {
        s_u64_lut[threadIdx.x] = iq2xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ2_XS) {
        s_u64_lut[threadIdx.x] = iq2xs_grid[threadIdx.x];
        s_u64_lut[threadIdx.x + 256] = iq2xs_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += 256) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) {
        if (threadIdx.x < 128) s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == QT_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    if constexpr (kNeedsLds) {
        LDS_BARRIER();
    }

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= n_ff) return;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int n_blocks = (QT == QT_Q2_0) ? (k >> 6) : ((QT == QT_Q8_0) ? (k >> 5) : (k >> 8));
    const size_t row_bytes = static_cast<size_t>(n_blocks) * BLK_BYTES;

    const uint8_t* wr = w_up + static_cast<size_t>(row) * row_bytes;
    float acc = 0.0f;
    if constexpr (QT == QT_Q2_0) {
        const int sub_blk = lane >> 4, sub_q = lane & 15;
        for (int ib = sub_blk; ib < n_blocks; ib += 2) {
            const uint8_t* b = wr + static_cast<size_t>(ib) * 18;
            const Q81Block& qx = xq[ib * 2 + (sub_q >> 3)];
            const int32_t w4 = static_cast<int32_t>(s_u32_lut[b[2 + sub_q]]);
            acc = fmaf(rd_f16(b) * qx.d, static_cast<float>(rdna4_sdot4(w4, qx.q[sub_q & 7], 0)), acc);
        }
    } else if constexpr (QT == QT_Q8_0) {
        const int sub_blk = lane >> 3, sub_q = lane & 7;
        for (int ib = sub_blk; ib < n_blocks; ib += 4) {
            const uint8_t* b = wr + static_cast<size_t>(ib) * 34;
            const int32_t w4 = static_cast<int32_t>(rd_u32(b + 2 + sub_q * 4));
            acc = fmaf(rd_f16(b) * xq[ib].d, static_cast<float>(rdna4_sdot4(w4, xq[ib].q[sub_q], 0)), acc);
        }
    } else if constexpr (QT == QT_IQ3_S || QT == QT_IQ3_XXS || QT == QT_IQ2_S || QT == QT_IQ2_XS || QT == QT_IQ2_XXS || QT == QT_IQ4_XS || QT == QT_Q4_K) {
        const int sb_off = lane >> 3;
        const int sb_ib32 = lane & 7;
        for (int ib = sb_off; ib < n_blocks; ib += 4) {
            const uint8_t* b = wr + static_cast<size_t>(ib) * BLK_BYTES;
            acc += dot_sb32_q8_1<QT>(b, sb_ib32, xq[ib * 8 + sb_ib32], s_u32_lut, s_u64_lut, s_xor, s_add, s_ksigns, s_iq4nl);
        }
    } else {
        for (int ib = 0; ib < n_blocks; ++ib) {
            const Q81Block& qx = xq[ib * 8 + ib32];
            const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
            const float xd = qx.d;
            const float xs = (QT == QT_Q4_K && l == 0) ? qx.s : 0.0f;
            const int32_t sx8_pre = (QT == QT_Q2_K || QT == QT_Q3_K || QT == QT_IQ1_S || QT == QT_IQ1_M || QT == QT_RP2_IQ1 || QT == QT_RP3_Q3K)
                ? rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0))
                : 0;
            const uint8_t* b = wr + static_cast<size_t>(ib) * BLK_BYTES;
            acc += dot_superblock256_q8_1<QT>(b, lane, ib32, l, x01.x, x01.y, xd, xs, sx8_pre, s_u32_lut, s_u64_lut, s_xor, s_add, s_ksigns, s_iq4nl);
        }
    }
    const float u = wave32_reduce_sum_q(acc);
    if (lane == 0) {
        const float g = gate_f32[row];
        gate_f32[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// Dedicated 2-row/wave Q3_K FFN Up + SwiGLU kernel (amortizes xq & sx8 across 2 rows).
__global__ __launch_bounds__(256, 4) void matmul_quant_q8_1_ffn_up_swiglu_q3_k_2row_kernel(
    const Q81Block* __restrict__ xq,
    const uint8_t* __restrict__  w_up,
    float* __restrict__          gate_f32,
    int32_t                      n_ff,
    int32_t                      k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row0    = (blockIdx.x * 8 + wave_id) * 2;
    if (row0 >= n_ff) return;

    const int n_blocks = k >> 8;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 110;
    const uint8_t* wr0 = w_up + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* wr1 = wr0 + row_bytes;
    const int ib32 = lane >> 2, l = lane & 3;
    const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
    const int is = n128 * 8 + j * 2 + half16;
    const int shift = 2 * j, h_shift = n128 * 4 + j;
    const int q_off = 32 + n128 * 32 + half16 * 16 + sub8 * 8;
    const int hm_off = half16 * 16 + sub8 * 8;
    const int sc_lo_off = (is < 8) ? (96 + is) : (96 + is - 8);
    const int sc_lo_sh  = (is < 8) ? 0 : 4;
    const int sc_hi_off = 104 + (is & 3);
    const int sc_hi_sh  = 2 * (is >> 2);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int ib = 0; ib < n_blocks; ++ib) {
        const Q81Block& qx = xq[ib * 8 + ib32];
        const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
        const float xd = qx.d;
        const int32_t sx8_4 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0)) << 2;
        const uint8_t* b0 = wr0 + static_cast<size_t>(ib) * 110;
        const uint8_t* b1 = wr1 + static_cast<size_t>(ib) * 110;
        {
            const uint8_t sc_lo = (b0[sc_lo_off] >> sc_lo_sh) & 0x0Fu;
            const uint8_t sc_hi = (b0[sc_hi_off] >> sc_hi_sh) & 0x03u;
            const float dl = rd_f16(b0 + 108) * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
            const uint32_t h0 = ((rd_u32(b0 + hm_off)     >> h_shift) & 0x01010101u) << 2;
            const uint32_t h1 = ((rd_u32(b0 + hm_off + 4) >> h_shift) & 0x01010101u) << 2;
            const int32_t w0 = static_cast<int32_t>(((rd_u32(b0 + q_off)     >> shift) & 0x03030303u) | h0);
            const int32_t w1 = static_cast<int32_t>(((rd_u32(b0 + q_off + 4) >> shift) & 0x03030303u) | h1);
            acc0 = fmaf(dl * xd, static_cast<float>(rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0)) - sx8_4), acc0);
        }
        if (row0 + 1 < n_ff) {
            const uint8_t sc_lo = (b1[sc_lo_off] >> sc_lo_sh) & 0x0Fu;
            const uint8_t sc_hi = (b1[sc_hi_off] >> sc_hi_sh) & 0x03u;
            const float dl = rd_f16(b1 + 108) * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
            const uint32_t h0 = ((rd_u32(b1 + hm_off)     >> h_shift) & 0x01010101u) << 2;
            const uint32_t h1 = ((rd_u32(b1 + hm_off + 4) >> h_shift) & 0x01010101u) << 2;
            const int32_t w0 = static_cast<int32_t>(((rd_u32(b1 + q_off)     >> shift) & 0x03030303u) | h0);
            const int32_t w1 = static_cast<int32_t>(((rd_u32(b1 + q_off + 4) >> shift) & 0x03030303u) | h1);
            acc1 = fmaf(dl * xd, static_cast<float>(rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0)) - sx8_4), acc1);
        }
    }
    const float u0 = wave32_reduce_sum_q(acc0);
    const float u1 = wave32_reduce_sum_q(acc1);
    if (lane == 0) {
        const float g0 = gate_f32[row0];
        gate_f32[row0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (row0 + 1 < n_ff) {
            const float g1 = gate_f32[row0 + 1];
            gate_f32[row0 + 1] = (g1 / (1.0f + expf(-g1))) * u1;
        }
    }
}

extern "C" {

int32_t my_hip_glimmer_gemv_qkvg_q8_1_f32(
    const uint8_t* x_q8_1,
    const uint8_t* wq, int32_t qt_q, int32_t n_q, float* yq,
    const uint8_t* wk, int32_t qt_k, int32_t n_k, float* yk,
    const uint8_t* wv, int32_t qt_v, int32_t n_v, float* yv,
    const uint8_t* wg, int32_t qt_g, int32_t n_g, float* yg,
    int32_t        k,
    void*          stream
) {
    const int total_wgs = ((n_q + 7) >> 3) + ((n_k + 7) >> 3) + ((n_v + 7) >> 3) + ((n_g + 7) >> 3);
    hipLaunchKernelGGL(
        glimmer_gemv_qkvg_q8_1_kernel,
        dim3(total_wgs), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const Q81Block*>(x_q8_1),
        wq, qt_q, n_q, yq,
        wk, qt_k, n_k, yk,
        wv, qt_v, n_v, yv,
        wg, qt_g, n_g, yg,
        k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_glimmer_gemv_ffn_swiglu_q8_1_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w_gate, int32_t qt_gate,
    const uint8_t* w_up,   int32_t qt_up,
    float*         gate_tmp_f32,
    uint8_t*       out_q8_1,
    int32_t        n_ff,
    int32_t        k,
    void*          stream
) {
    if (n_ff <= 0 || (n_ff & 31) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipStream_t s = static_cast<hipStream_t>(stream);
    const Q81Block* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    Q81Block* yq = reinterpret_cast<Q81Block*>(out_q8_1);
    const dim3 grid((n_ff + 7) >> 3);
    const dim3 block(256);

    if (qt_gate == qt_up) {
        switch (qt_gate) {
            case QT_Q8_0:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_Q8_0, 34>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_Q2_0:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_Q2_0, 18>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_Q2_K:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_Q2_K, 84>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_Q3_K:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_Q3_K, 110>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_Q4_K:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_Q4_K, 144>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_IQ1_S:   hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_IQ1_S, 50>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_IQ1_M:   hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_IQ1_M, 56>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_IQ2_XXS: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_IQ2_XXS, 66>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_IQ2_XS:  hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_IQ2_XS, 74>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_IQ2_S:   hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_IQ2_S, 82>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_IQ3_XXS: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_IQ3_XXS, 98>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_IQ3_S:   hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_IQ3_S, 110>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_IQ4_XS:  hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_IQ4_XS, 136>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_RP2_IQ1: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_RP2_IQ1, 100>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_RP3_Q3K: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_RP3_Q3K, 116>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            case QT_RP3_IQ2: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_homo_swiglu_kernel<QT_RP3_IQ2, 116>), grid, block, 0, s, xq, w_gate, w_up, gate_tmp_f32, n_ff, k); break;
            default:         return static_cast<int32_t>(hipErrorInvalidValue);
        }
        return my_hip_quantize_q8_1_f32(gate_tmp_f32, out_q8_1, n_ff, stream);
    }

    int32_t rc = my_hip_matmul_quant_q8_1_f32(x_q8_1, w_gate, gate_tmp_f32, qt_gate, n_ff, k, stream);
    if (rc != 0) return rc;
    switch (qt_up) {
        case QT_Q8_0:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_Q8_0, 34>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_Q2_0:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_Q2_0, 18>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_Q2_K:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_Q2_K, 84>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_Q3_K:    hipLaunchKernelGGL(matmul_quant_q8_1_ffn_up_swiglu_q3_k_2row_kernel, dim3((n_ff + 15) >> 4), block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_Q4_K:    hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_Q4_K, 144>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_IQ1_S:   hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_IQ1_S, 50>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_IQ1_M:   hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_IQ1_M, 56>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_IQ2_XXS: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_IQ2_XXS, 66>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_IQ2_XS:  hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_IQ2_XS, 74>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_IQ2_S:   hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_IQ2_S, 82>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_IQ3_XXS: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_IQ3_XXS, 98>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_IQ3_S:   hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_IQ3_S, 110>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_IQ4_XS:  hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_IQ4_XS, 136>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_RP2_IQ1: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_RP2_IQ1, 100>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_RP3_Q3K: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_RP3_Q3K, 116>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        case QT_RP3_IQ2: hipLaunchKernelGGL((matmul_quant_q8_1_ffn_up_swiglu_kernel<QT_RP3_IQ2, 116>), grid, block, 0, s, xq, w_up, gate_tmp_f32, n_ff, k); break;
        default:         return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return my_hip_quantize_q8_1_f32(gate_tmp_f32, out_q8_1, n_ff, stream);
}

} // extern "C"

// ============================================================================
// GPU Load-Time Lossless Weight Repacker (1 thread per 256-elem superblock)
// ============================================================================

__device__ __forceinline__ uint8_t encode_iq2_val(int8_t v) {
    if (v <= -35) return 0; // -43
    if (v <= -16) return 1; // -25
    if (v <    0) return 2; //  -8
    if (v <=  16) return 3; //  +8
    if (v <=  35) return 4; // +25
    return 5;               // +43
}

__global__ __launch_bounds__(256) void repack_quant_256_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__       dst,
    int32_t                     src_type,
    int32_t                     dst_type,
    int32_t                     total_blocks
) {
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= total_blocks) return;

    const int src_blk = quant_block_bytes(src_type);
    const int dst_blk = quant_block_bytes(dst_type);
    const uint8_t* sb = src + ib * src_blk;
    uint8_t*       db = dst + ib * dst_blk;

    if (dst_type == QT_RP2_IQ1 && src_type == QT_IQ1_S) {
        const float d = rd_f16(sb);
        uint32_t dmask = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint16_t qh = rd_u16(sb + 34 + 2 * ib32);
            const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
            __half hdl = __float2half(dl);
            uint16_t hbits;
            __builtin_memcpy(&hbits, &hdl, 2);
            __builtin_memcpy(db + 64 + (ib32 * 2 + 0) * 2, &hbits, 2);
            __builtin_memcpy(db + 64 + (ib32 * 2 + 1) * 2, &hbits, 2);
            if (qh & 0x8000u) {
                dmask |= (0xFu << (ib32 * 4));
            }
            for (int l = 0; l < 4; ++l) {
                const uint32_t gidx = static_cast<uint32_t>(sb[2 + 4 * ib32 + l])
                    | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
                const uint64_t g64 = iq1s_grid[gidx];
                uint16_t q16 = 0;
                for (int j = 0; j < 8; ++j) {
                    const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
                    q16 |= static_cast<uint16_t>(static_cast<uint32_t>(gv + 1) << (2 * j));
                }
                __builtin_memcpy(db + (ib32 * 4 + l) * 2, &q16, 2);
            }
        }
        __builtin_memcpy(db + 96, &dmask, 4);
    } else if (dst_type == QT_RP2_IQ1 && src_type == QT_IQ1_M) {
        const uint16_t sc0 = rd_u16(sb + 48), sc1 = rd_u16(sb + 50), sc2 = rd_u16(sb + 52), sc3 = rd_u16(sb + 54);
        const uint16_t s16 = static_cast<uint16_t>(
            (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        __half dh; __builtin_memcpy(&dh, &s16, 2);
        const float d = __half2float(dh);
        uint32_t dmask = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint16_t scv = rd_u16(sb + 48 + 2 * (ib32 >> 1));
            for (int h = 0; h < 2; ++h) {
                const int sh = 6 * (ib32 & 1) + (h ? 3 : 0);
                const float dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
                __half hdl = __float2half(dl);
                uint16_t hbits; __builtin_memcpy(&hbits, &hdl, 2);
                __builtin_memcpy(db + 64 + (ib32 * 2 + h) * 2, &hbits, 2);
            }
            for (int l = 0; l < 4; ++l) {
                const uint8_t qh_b = sb[32 + 2 * ib32 + (l >> 1)];
                const int qh_sh = 4 * (l & 1);
                const uint32_t gidx = static_cast<uint32_t>(sb[4 * ib32 + l])
                    | (static_cast<uint32_t>((qh_b >> qh_sh) & 7) << 8);
                if ((qh_b >> qh_sh) & 8) {
                    dmask |= (1u << (ib32 * 4 + l));
                }
                const uint64_t g64 = iq1s_grid[gidx];
                uint16_t q16 = 0;
                for (int j = 0; j < 8; ++j) {
                    const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
                    q16 |= static_cast<uint16_t>(static_cast<uint32_t>(gv + 1) << (2 * j));
                }
                __builtin_memcpy(db + (ib32 * 4 + l) * 2, &q16, 2);
            }
        }
        __builtin_memcpy(db + 96, &dmask, 4);
    } else if (dst_type == QT_RP3_Q3K && src_type == QT_Q3_K) {
        // Copy FP16 d_all to db[112..113]
        db[112] = sb[108]; db[113] = sb[109]; db[114] = 0; db[115] = 0;
        for (int is = 0; is < 16; ++is) {
            const uint8_t sc_lo = (is < 8) ? (sb[96 + is] & 0x0Fu) : ((sb[96 + (is - 8)] >> 4) & 0x0Fu);
            const uint8_t sc_hi = (sb[104 + (is & 3)] >> (2 * (is >> 2))) & 0x03u;
            db[96 + is] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32));
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
            const int shift = 2 * j;
            const uint8_t m_bit = static_cast<uint8_t>(1u << (n128 * 4 + j));
            const uint8_t* q  = sb + 32 + n128 * 32 + half16 * 16 + sub8 * 8;
            const uint8_t* hm = sb + half16 * 16 + sub8 * 8;
            uint32_t bits24 = 0;
            for (int e = 0; e < 8; ++e) {
                const uint32_t code = static_cast<uint32_t>(((q[e] >> shift) & 3) + ((hm[e] & m_bit) ? 4 : 0));
                bits24 |= (code << (3 * e));
            }
            db[lane * 3 + 0] = static_cast<uint8_t>(bits24 & 0xFFu);
            db[lane * 3 + 1] = static_cast<uint8_t>((bits24 >> 8) & 0xFFu);
            db[lane * 3 + 2] = static_cast<uint8_t>((bits24 >> 16) & 0xFFu);
        }
    } else if (dst_type == QT_RP3_IQ2 && (src_type == QT_IQ2_XXS || src_type == QT_IQ2_XS)) {
        db[112] = sb[0]; db[113] = sb[1]; db[114] = 0; db[115] = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            if (src_type == QT_IQ2_XXS) {
                const uint32_t aux0 = rd_u32(sb + 2 + 8 * ib32);
                const uint32_t aux1 = rd_u32(sb + 2 + 8 * ib32 + 4);
                const uint8_t sc = static_cast<uint8_t>(aux1 >> 28);
                db[96 + ib32 * 2 + 0] = sc;
                db[96 + ib32 * 2 + 1] = sc;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                    const uint8_t sg = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    uint32_t bits24 = 0;
                    for (int e = 0; e < 8; ++e) {
                        const int8_t mag = static_cast<int8_t>((g64 >> (8 * e)) & 0xFFu);
                        const int8_t val = ((sg >> e) & 1u) ? -mag : mag;
                        bits24 |= (static_cast<uint32_t>(encode_iq2_val(val)) << (3 * e));
                    }
                    const int lane = ib32 * 4 + l;
                    db[lane * 3 + 0] = static_cast<uint8_t>(bits24 & 0xFFu);
                    db[lane * 3 + 1] = static_cast<uint8_t>((bits24 >> 8) & 0xFFu);
                    db[lane * 3 + 2] = static_cast<uint8_t>((bits24 >> 16) & 0xFFu);
                }
            } else { // QT_IQ2_XS
                const uint8_t sc = sb[66 + ib32];
                db[96 + ib32 * 2 + 0] = sc & 15u;
                db[96 + ib32 * 2 + 1] = sc >> 4;
                for (int l = 0; l < 4; ++l) {
                    const int lane = ib32 * 4 + l;
                    const uint16_t q = rd_u16(sb + 2 + 2 * lane);
                    const uint64_t g64 = iq2xs_grid[q & 511u];
                    const uint8_t sg = ksigns_iq2xs[q >> 9];
                    uint32_t bits24 = 0;
                    for (int e = 0; e < 8; ++e) {
                        const int8_t mag = static_cast<int8_t>((g64 >> (8 * e)) & 0xFFu);
                        const int8_t val = ((sg >> e) & 1u) ? -mag : mag;
                        bits24 |= (static_cast<uint32_t>(encode_iq2_val(val)) << (3 * e));
                    }
                    db[lane * 3 + 0] = static_cast<uint8_t>(bits24 & 0xFFu);
                    db[lane * 3 + 1] = static_cast<uint8_t>((bits24 >> 8) & 0xFFu);
                    db[lane * 3 + 2] = static_cast<uint8_t>((bits24 >> 16) & 0xFFu);
                }
            }
        }
    } else if (dst_type == QT_RP4_IQ2S && src_type == QT_IQ2_S) {
        // 138 B/256: [0..2) fp16 d, [2..10) sc[8], [10..138) 16 u x 2 h x uint32 (8 x 4-bit code in 0..5)
        db[0] = sb[0]; db[1] = sb[1];
        for (int i = 0; i < 8; ++i) db[2 + i] = sb[74 + i];
        for (int u = 0; u < 16; ++u) {
            const int ib32 = u >> 1;
            const int p    = u & 1;
            const uint32_t qh = sb[66 + ib32];
            for (int h = 0; h < 2; ++h) {
                const int l = (p << 1) | h;
                const uint32_t gidx = static_cast<uint32_t>(sb[2 + 4 * ib32 + l])
                    | ((qh << (8 - 2 * l)) & 0x300u);
                const uint64_t g64 = iq2s_grid[gidx];
                const uint8_t  sg  = sb[34 + 4 * ib32 + l];
                uint32_t q32 = 0;
                for (int e = 0; e < 8; ++e) {
                    const uint8_t mag = static_cast<uint8_t>((g64 >> (8 * e)) & 0xFFu); // 8, 25, 43
                    const bool neg = ((sg >> e) & 1u) != 0;
                    const uint32_t m = static_cast<uint32_t>(mag >> 4); // 0, 1, 2
                    const uint32_t code = neg ? (2u - m) : (3u + m);
                    q32 |= (code << (4 * ((e & 3) * 2 + (e >> 2))));
                }
                __builtin_memcpy(db + 10 + (u * 2 + h) * 4, &q32, 4);
            }
        }
    } else if (dst_type == QT_RP4_IQ3S && src_type == QT_IQ3_S) {
        // 134 B/256: [0..2) fp16 d, [2..6) sc32, [6..134) 32 x uint32_t (8 x 4-bit sign+index code)
        db[0] = sb[0]; db[1] = sb[1];
        for (int i = 0; i < 4; ++i) db[2 + i] = sb[106 + i];
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t qh = sb[66 + ib32];
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = sb[74 + 4 * ib32 + l];
                const uint32_t g1 = iq3s_grid[static_cast<uint32_t>(sb[2 + 8 * ib32 + 2 * l])     | ((qh << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = iq3s_grid[static_cast<uint32_t>(sb[2 + 8 * ib32 + 2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u)];
                uint32_t q32 = 0;
                for (int e = 0; e < 8; ++e) {
                    const int mag = (e < 4) ? static_cast<int>((g1 >> (8 * e)) & 0xFFu)
                                            : static_cast<int>((g2 >> (8 * (e - 4))) & 0xFFu);
                    const uint32_t neg = ((sg >> e) & 1u) ? 8u : 0u;
                    const uint32_t code = (static_cast<uint32_t>(mag - 1) >> 1) | neg;
                    q32 |= (code << (4 * ((e & 3) * 2 + (e >> 2))));
                }
                __builtin_memcpy(db + 6 + (ib32 * 4 + l) * 4, &q32, 4);
            }
        }
    } else if (dst_type == QT_RP4_IQ3XXS && src_type == QT_IQ3_XXS) {
        // 134 B/256: [0..2) fp16 d, [2..6) sc32, [6..134) 32 x uint32_t (8 x 4-bit sign+idx code)
        db[0] = sb[0]; db[1] = sb[1];
        uint32_t sc32 = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = rd_u32(sb + 66 + 4 * ib32);
            sc32 |= ((aux32 >> 28) << (4 * ib32));
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint32_t g1 = iq3xxs_grid[sb[2 + 8 * ib32 + 2 * l]];
                const uint32_t g2 = iq3xxs_grid[sb[2 + 8 * ib32 + 2 * l + 1]];
                uint32_t q32 = 0;
                for (int e = 0; e < 8; ++e) {
                    const int mag = (e < 4) ? static_cast<int>((g1 >> (8 * e)) & 0xFFu)
                                            : static_cast<int>((g2 >> (8 * (e - 4))) & 0xFFu);
                    const int m = (mag == 62) ? 7 : ((mag - 4) >> 3);
                    const int code = m | (((sg >> e) & 1u) ? 8 : 0);
                    q32 |= (static_cast<uint32_t>(code) << (4 * ((e & 3) * 2 + (e >> 2))));
                }
                __builtin_memcpy(db + 6 + (ib32 * 4 + l) * 4, &q32, 4);
            }
        }
        __builtin_memcpy(db + 2, &sc32, 4);
    }
}

// ============================================================================
// Fast Wave32 Parallel Dequantize-to-F16 Kernels (for RDNA4 WMMA Prefill)
// ============================================================================

__device__ __forceinline__ uint4 pack_f16x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    uint4 out;
    __half2 h01 = __floats2half2_rn(v0, v1);
    __half2 h23 = __floats2half2_rn(v2, v3);
    __half2 h45 = __floats2half2_rn(v4, v5);
    __half2 h67 = __floats2half2_rn(v6, v7);
    __builtin_memcpy(&out.x, &h01, 4);
    __builtin_memcpy(&out.y, &h23, 4);
    __builtin_memcpy(&out.z, &h45, 4);
    __builtin_memcpy(&out.w, &h67, 4);
    return out;
}

__global__ __launch_bounds__(256) void dequantize_q8_0_f16_kernel(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__      dst,
    int64_t                     n_blocks
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib  = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib >= n_blocks) return;
    const uint8_t* b = src + static_cast<size_t>(ib) * 34;
    const float d = rd_f16(b);
    const float v = static_cast<float>(static_cast<int8_t>(b[2 + lane])) * d;
    __half h = __float2half(v);
    uint16_t bits;
    __builtin_memcpy(&bits, &h, 2);
    dst[static_cast<size_t>(ib) * 32 + lane] = bits;
}

__global__ __launch_bounds__(256) void dequantize_q2_0_f16_kernel(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__      dst,
    int64_t                     n_blocks
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib  = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib >= n_blocks) return;
    const uint8_t* b = src + static_cast<size_t>(ib) * 18;
    const float d = rd_f16(b);
    const int e0 = lane << 1;
    const uint8_t qb = b[2 + (e0 >> 2)];
    const int sh = (e0 & 3) * 2;
    const float v0 = static_cast<float>(((qb >> sh) & 3) - 1) * d;
    const float v1 = static_cast<float>(((qb >> (sh + 2)) & 3) - 1) * d;
    __half2 h2 = __floats2half2_rn(v0, v1);
    uint32_t bits;
    __builtin_memcpy(&bits, &h2, 4);
    reinterpret_cast<uint32_t*>(dst)[static_cast<size_t>(ib) * 32 + lane] = bits;
}

// 1 wave32 per 256-elem superblock (8 waves/WG).
// kOutI8=false: writes 8 _Float16s (16 B uint4) per lane to dst.
// kOutI8=true : wave32 max-abs reduction -> 8 int8_ts (8 B uint2) per lane + 1 float scale.
template <int QT, int BLK_BYTES, bool kOutI8 = false>
__global__ __launch_bounds__(256, 4) void dequantize_256_f16_kernel(
    const uint8_t* __restrict__ src,
    void* __restrict__          dst,
    float* __restrict__         dst_scales,
    int64_t                     n_blocks
) {
    constexpr bool kNeedsSign = (QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S);
    constexpr bool kNeedsLds  = (kNeedsSign || QT == QT_IQ4_XS);
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == QT_IQ3_XXS) ? 256 : ((QT == QT_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == QT_IQ2_XXS) ? 256 : ((QT == QT_IQ2_XS) ? 512 : ((QT == QT_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == QT_IQ4_XS) ? 16 : 1];

    if constexpr (kNeedsSign) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4[threadIdx.x];
        }
    }
    if constexpr (QT == QT_IQ3_XXS) {
        s_u32_lut[threadIdx.x] = iq3xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ3_S) {
        s_u32_lut[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_u32_lut[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_XXS) {
        s_u64_lut[threadIdx.x] = iq2xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ2_XS) {
        s_u64_lut[threadIdx.x] = iq2xs_grid[threadIdx.x];
        s_u64_lut[threadIdx.x + 256] = iq2xs_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += 256) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) {
        if (threadIdx.x < 128) s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == QT_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    if constexpr (kNeedsLds) {
        LDS_BARRIER();
    }

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib  = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib >= n_blocks) return;

    const uint8_t* b = src + static_cast<size_t>(ib) * BLK_BYTES;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    float v[8];

    auto unpack_signed_pair = [&](uint32_t w0, uint32_t w1, float scale) {
        v[0] = static_cast<float>(static_cast<int8_t>(w0 >>  0)) * scale;
        v[1] = static_cast<float>(static_cast<int8_t>(w0 >>  8)) * scale;
        v[2] = static_cast<float>(static_cast<int8_t>(w0 >> 16)) * scale;
        v[3] = static_cast<float>(static_cast<int8_t>(w0 >> 24)) * scale;
        v[4] = static_cast<float>(static_cast<int8_t>(w1 >>  0)) * scale;
        v[5] = static_cast<float>(static_cast<int8_t>(w1 >>  8)) * scale;
        v[6] = static_cast<float>(static_cast<int8_t>(w1 >> 16)) * scale;
        v[7] = static_cast<float>(static_cast<int8_t>(w1 >> 24)) * scale;
    };

    if constexpr (QT == QT_IQ3_S) {
        const float d = rd_f16(b);
        const uint8_t sc = b[106 + (ib32 >> 1)];
        const float db = d * static_cast<float>(1 + 2 * ((ib32 & 1) ? (sc >> 4) : (sc & 15)));
        const uint8_t qh = b[66 + ib32];
        const uint8_t sg = b[74 + 4 * ib32 + l];
        const uint16_t qs2 = rd_u16(b + 2 + 8 * ib32 + 2 * l);
        const uint32_t g1 = s_u32_lut[(qs2 & 0xFFu) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = s_u32_lut[(qs2 >> 8)    | ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u)];
        unpack_signed_pair((g1 ^ s_xor[sg & 15u]) + s_add[sg & 15u], (g2 ^ s_xor[sg >> 4]) + s_add[sg >> 4], db);
    } else if constexpr (QT == QT_IQ3_XXS) {
        const float d = rd_f16(b);
        const uint32_t aux32 = rd_u32(b + 66 + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint8_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
        const uint16_t qs2 = rd_u16(b + 2 + 8 * ib32 + 2 * l);
        unpack_signed_pair(
            (s_u32_lut[qs2 & 0xFFu] ^ s_xor[sg & 15u]) + s_add[sg & 15u],
            (s_u32_lut[qs2 >> 8]    ^ s_xor[sg >> 4])  + s_add[sg >> 4], db);
    } else if constexpr (QT == QT_IQ2_S) {
        const float d = rd_f16(b);
        const uint8_t sc = b[74 + ib32];
        const float dl = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
        const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
            | ((static_cast<uint32_t>(b[66 + ib32]) << (8 - 2 * l)) & 0x300u);
        const uint64_t g64 = s_u64_lut[gidx];
        const uint8_t sg = b[34 + 4 * ib32 + l];
        unpack_signed_pair(
            (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
            (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4], dl);
    } else if constexpr (QT == QT_IQ2_XS) {
        const float d = rd_f16(b);
        const uint8_t sc = b[66 + ib32];
        const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
        const uint16_t q = rd_u16(b + 2 + 2 * lane);
        const uint64_t g64 = s_u64_lut[q & 511u];
        const uint8_t sg = s_ksigns[q >> 9];
        unpack_signed_pair(
            (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
            (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4], db);
    } else if constexpr (QT == QT_IQ2_XXS) {
        const float d = rd_f16(b);
        const uint32_t aux0 = rd_u32(b + 2 + 8 * ib32);
        const uint32_t aux1 = rd_u32(b + 6 + 8 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        const uint64_t g64 = s_u64_lut[(aux0 >> (8 * l)) & 0xFFu];
        const uint8_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
        unpack_signed_pair(
            (static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u],
            (static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4], db);
    } else if constexpr (QT == QT_IQ1_S) {
        const float d = rd_f16(b);
        const uint16_t qh = rd_u16(b + 34 + 2 * ib32);
        const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
        const float delta = (qh & 0x8000u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
        const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
            | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
        const uint64_t g64 = iq1s_grid[gidx];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = dl * (static_cast<float>(static_cast<int8_t>((g64 >> (8 * e)) & 0xFFu)) + delta);
        }
    } else if constexpr (QT == QT_IQ1_M) {
        const uint16_t sc0 = rd_u16(b + 48), sc1 = rd_u16(b + 50), sc2 = rd_u16(b + 52), sc3 = rd_u16(b + 54);
        const uint16_t s16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        __half dh; __builtin_memcpy(&dh, &s16, 2);
        const float d = __half2float(dh);
        const uint16_t scv = rd_u16(b + 48 + 2 * (ib32 >> 1));
        const int sh = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
        const float dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
        const uint8_t qh_b = b[32 + 2 * ib32 + (l >> 1)];
        const int qh_sh = 4 * (l & 1);
        const uint32_t gidx = static_cast<uint32_t>(b[4 * ib32 + l]) | (static_cast<uint32_t>((qh_b >> qh_sh) & 7) << 8);
        const float delta = ((qh_b >> qh_sh) & 8) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
        const uint64_t g64 = iq1s_grid[gidx];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = dl * (static_cast<float>(static_cast<int8_t>((g64 >> (8 * e)) & 0xFFu)) + delta);
        }
    } else if constexpr (QT == QT_RP2_IQ1) {
        const uint16_t q16 = rd_u16(b + lane * 2);
        const float dl = rd_f16(b + 64 + (lane >> 1) * 2);
        const float delta_m1 = ((rd_u32(b + 96) >> lane) & 1u) ? (-SWIK_IQ1S_DELTA - 1.0f) : (SWIK_IQ1S_DELTA - 1.0f);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = dl * (static_cast<float>((q16 >> (2 * e)) & 3u) + delta_m1);
        }
    } else if constexpr (QT == QT_IQ4_XS) {
        const float d = rd_f16(b);
        const uint16_t sh = rd_u16(b + 2);
        const int ls = ((b[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (((sh >> (2 * ib32)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib32 + 8 * (l & 1);
        const int hi = (l >= 2) ? 4 : 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = dl * static_cast<float>(s_iq4nl[(qs[e] >> hi) & 15]);
        }
    } else if constexpr (QT == QT_Q4_K) {
        const int j64 = lane >> 3, is_hi = (lane >> 2) & 1, hi = is_hi ? 4 : 0;
        const float d = rd_f16(b), mn = rd_f16(b + 2);
        uint8_t s_u8, m_u8;
        get_scale_min_k4(2 * j64 + is_hi, b + 4, s_u8, m_u8);
        const float dl = d * static_cast<float>(s_u8);
        const float ml = mn * static_cast<float>(m_u8);
        const uint8_t* q = b + 16 + 32 * j64 + 8 * l;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = fmaf(dl, static_cast<float>((q[e] >> hi) & 15), -ml);
        }
    } else if constexpr (QT == QT_Q2_K) {
        const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
        const uint8_t sc = b[n128 * 8 + j * 2 + half16];
        const float dl = rd_f16(b + 80) * static_cast<float>(sc & 0xF);
        const float ml = rd_f16(b + 82) * static_cast<float>(sc >> 4);
        const int shift = 2 * j;
        const uint8_t* q = b + 16 + n128 * 32 + half16 * 16 + sub8 * 8;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = fmaf(dl, static_cast<float>((q[e] >> shift) & 3), -ml);
        }
    } else if constexpr (QT == QT_Q3_K) {
        const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
        const int is = n128 * 8 + j * 2 + half16;
        const uint8_t sc_lo = (is < 8) ? (b[96 + is] & 0x0Fu) : ((b[96 + (is - 8)] >> 4) & 0x0Fu);
        const uint8_t sc_hi = (b[104 + (is & 3)] >> (2 * (is >> 2))) & 0x03u;
        const float dl = rd_f16(b + 108) * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
        const int shift = 2 * j;
        const uint8_t m_bit = static_cast<uint8_t>(1u << (n128 * 4 + j));
        const uint8_t* q  = b + 32 + n128 * 32 + half16 * 16 + sub8 * 8;
        const uint8_t* hm = b + half16 * 16 + sub8 * 8;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int qv = static_cast<int>((q[e] >> shift) & 3) - ((hm[e] & m_bit) ? 0 : 4);
            v[e] = dl * static_cast<float>(qv);
        }
    }

    if constexpr (!kOutI8) {
        (void)dst_scales;
        reinterpret_cast<uint4*>(dst)[static_cast<size_t>(ib) * 32 + lane] =
            pack_f16x8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    } else {
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])))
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
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            p8[e] = static_cast<int8_t>(__float2int_rn(v[e] * inv_s));
        }
        reinterpret_cast<uint2*>(dst)[static_cast<size_t>(ib) * 32 + lane] = pk;
        if (lane == 0) {
            dst_scales[ib] = scale;
        }
    }
}

__global__ __launch_bounds__(256, 4) void dequantize_q8_0_i8_blk256_kernel(
    const uint8_t* __restrict__ src,
    int8_t* __restrict__        dst_i8,
    float* __restrict__         dst_scales,
    int64_t                     n_blocks_256
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib256 = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib256 >= n_blocks_256) return;

    const int sub32 = lane >> 2;
    const int off8  = (lane & 3) * 8;
    const uint8_t* b = src + (static_cast<size_t>(ib256) * 8 + sub32) * 34;
    const float d = rd_f16(b);
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = static_cast<float>(static_cast<int8_t>(b[2 + off8 + e])) * d;
        amax = fmaxf(amax, fabsf(v[e]));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    const float scale = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint2 pk;
    int8_t* p8 = reinterpret_cast<int8_t*>(&pk);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        p8[e] = static_cast<int8_t>(__float2int_rn(v[e] * inv_s));
    }
    reinterpret_cast<uint2*>(dst_i8)[static_cast<size_t>(ib256) * 32 + lane] = pk;
    if (lane == 0) dst_scales[ib256] = scale;
}

__global__ __launch_bounds__(256, 4) void dequantize_q2_0_i8_blk256_kernel(
    const uint8_t* __restrict__ src,
    int8_t* __restrict__        dst_i8,
    float* __restrict__         dst_scales,
    int64_t                     n_blocks_256
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib256 = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib256 >= n_blocks_256) return;

    const int sub64 = lane >> 3;
    const int off8  = (lane & 7) * 8;
    const uint8_t* b = src + (static_cast<size_t>(ib256) * 4 + sub64) * 18;
    const float d = rd_f16(b);
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int idx = off8 + e;
        const uint8_t qb = b[2 + (idx >> 2)];
        const int sh = (idx & 3) * 2;
        v[e] = static_cast<float>(((qb >> sh) & 3) - 1) * d;
        amax = fmaxf(amax, fabsf(v[e]));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    const float scale = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint2 pk;
    int8_t* p8 = reinterpret_cast<int8_t*>(&pk);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        p8[e] = static_cast<int8_t>(__float2int_rn(v[e] * inv_s));
    }
    reinterpret_cast<uint2*>(dst_i8)[static_cast<size_t>(ib256) * 32 + lane] = pk;
    if (lane == 0) dst_scales[ib256] = scale;
}

// ============================================================================
// Small-Batch (M = 2..16) Q8_1 Quantized GEMM for Speculative Verify & DFlash
//   - Reads W from DRAM ONCE and decodes w0/w1 ONCE per superblock, then
//     accumulates MT tokens (MT=8 or MT=16) in registers via RDNA4 sudot4!
//   - Handles all 13 GGML quant types + QT_RP2_IQ1.
// ============================================================================

template <int MT>
__global__ __launch_bounds__(256, 4) void matmul_quant_q8_1_batch_q8_0_kernel(
    const Q81Block* __restrict__ xq, // [m, k/32]
    const uint8_t* __restrict__  w,
    float* __restrict__          y,  // [m, n]
    int32_t                      m,
    int32_t                      n,
    int32_t                      k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 8 + wave_id;
    const int m0      = static_cast<int>(blockIdx.y) * MT;
    if (row >= n || m0 >= m) return;
    const int m_rem = min(MT, m - m0);

    const int n_blocks = k >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int sub_blk = lane >> 3;
    const int sub_q   = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

    for (int ib = sub_blk; ib < n_blocks; ib += 4) {
        const uint8_t* b = wr + static_cast<size_t>(ib) * 34;
        const float d = rd_f16(b);
        const int32_t w4 = static_cast<int32_t>(rd_u32(b + 2 + sub_q * 4));
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < m_rem) {
                const Q81Block& qx = xq[static_cast<size_t>(m0 + t) * n_blocks + ib];
                const int32_t dot = rdna4_sdot4(w4, qx.q[sub_q], 0);
                acc[t] = fmaf(d * qx.d, static_cast<float>(dot), acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < m_rem) {
            const float sum = wave32_reduce_sum_q(acc[t]);
            if (lane == 0) y[static_cast<size_t>(m0 + t) * n + row] = sum;
        }
    }
}

template <int MT>
__global__ __launch_bounds__(256, 4) void matmul_quant_q8_1_batch_q2_0_kernel(
    const Q81Block* __restrict__ xq, // [m, k/32]
    const uint8_t* __restrict__  w,
    float* __restrict__          y,  // [m, n]
    int32_t                      m,
    int32_t                      n,
    int32_t                      k
) {
    __shared__ int32_t s_q2_lut[256];
    s_q2_lut[threadIdx.x] = pack_i8x4(
        ((threadIdx.x >> 0) & 3) - 1, ((threadIdx.x >> 2) & 3) - 1,
        ((threadIdx.x >> 4) & 3) - 1, ((threadIdx.x >> 6) & 3) - 1);
    LDS_BARRIER();

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 8 + wave_id;
    const int m0      = static_cast<int>(blockIdx.y) * MT;
    if (row >= n || m0 >= m) return;
    const int m_rem = min(MT, m - m0);

    const int n_blocks = k >> 6;
    const int n_q8 = k >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 18;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int sub_blk = lane >> 4;
    const int sub_q   = lane & 15;

    float acc[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

    for (int ib = sub_blk; ib < n_blocks; ib += 2) {
        const uint8_t* b = wr + static_cast<size_t>(ib) * 18;
        const float d = rd_f16(b);
        const int32_t w4 = s_q2_lut[b[2 + sub_q]];
        const int q8_idx = ib * 2 + (sub_q >> 3);
        const int q_off  = sub_q & 7;
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < m_rem) {
                const Q81Block& qx = xq[static_cast<size_t>(m0 + t) * n_q8 + q8_idx];
                const int32_t dot = rdna4_sdot4(w4, qx.q[q_off], 0);
                acc[t] = fmaf(d * qx.d, static_cast<float>(dot), acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < m_rem) {
            const float sum = wave32_reduce_sum_q(acc[t]);
            if (lane == 0) y[static_cast<size_t>(m0 + t) * n + row] = sum;
        }
    }
}

template <int QT, int BLK_BYTES, int MT>
__global__ __launch_bounds__(256, 4) void matmul_quant_q8_1_batch256_kernel(
    const Q81Block* __restrict__ xq, // [m, k/32]
    const uint8_t* __restrict__  w,
    float* __restrict__          y,  // [m, n]
    int32_t                      m,
    int32_t                      n,
    int32_t                      k
) {
    constexpr bool kNeedsSign = (QT == QT_IQ3_XXS || QT == QT_IQ3_S || QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ2_S);
    constexpr bool kNeedsLds  = (kNeedsSign || QT == QT_IQ4_XS);
    __shared__ uint32_t s_xor[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_add[kNeedsSign ? 16 : 1];
    __shared__ uint32_t s_u32_lut[(QT == QT_IQ3_XXS) ? 256 : ((QT == QT_IQ3_S) ? 512 : 1)];
    __shared__ uint64_t s_u64_lut[(QT == QT_IQ2_XXS) ? 256 : ((QT == QT_IQ2_XS) ? 512 : ((QT == QT_IQ2_S) ? 1024 : 1))];
    __shared__ uint8_t  s_ksigns[(QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) ? 128 : 1];
    __shared__ int8_t   s_iq4nl[(QT == QT_IQ4_XS) ? 16 : 1];

    if constexpr (kNeedsSign) {
        if (threadIdx.x < 16) {
            s_xor[threadIdx.x] = kSignXor4[threadIdx.x];
            s_add[threadIdx.x] = kSignAdd4[threadIdx.x];
        }
    }
    if constexpr (QT == QT_IQ3_XXS) {
        s_u32_lut[threadIdx.x] = iq3xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ3_S) {
        s_u32_lut[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_u32_lut[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_XXS) {
        s_u64_lut[threadIdx.x] = iq2xxs_grid[threadIdx.x];
    } else if constexpr (QT == QT_IQ2_XS) {
        s_u64_lut[threadIdx.x] = iq2xs_grid[threadIdx.x];
        s_u64_lut[threadIdx.x + 256] = iq2xs_grid[threadIdx.x + 256];
    } else if constexpr (QT == QT_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += 256) s_u64_lut[i] = iq2s_grid[i];
    }
    if constexpr (QT == QT_IQ2_XXS || QT == QT_IQ2_XS || QT == QT_IQ3_XXS) {
        if (threadIdx.x < 128) s_ksigns[threadIdx.x] = ksigns_iq2xs[threadIdx.x];
    }
    if constexpr (QT == QT_IQ4_XS) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    if constexpr (kNeedsLds) LDS_BARRIER();

    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 8 + wave_id;
    const int m0      = static_cast<int>(blockIdx.y) * MT;
    if (row >= n || m0 >= m) return;
    const int m_rem = min(MT, m - m0);

    const int n_blocks = k >> 8;
    const int n_q8     = k >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * BLK_BYTES;
    const uint8_t* wr = w + static_cast<size_t>(row) * row_bytes;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;

    float acc[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

    for (int ib = 0; ib < n_blocks; ++ib) {
        const uint8_t* b = wr + static_cast<size_t>(ib) * BLK_BYTES;
        int32_t w0 = 0, w1 = 0;
        float dl = 0.0f;
        float aux_ml = 0.0f; // used for Q4_K (-ml), Q2_K (-ml), IQ1/RP2 (delta)

        if constexpr (QT == QT_IQ3_S) {
            const float d = rd_f16(b);
            const uint8_t sc = b[106 + (ib32 >> 1)];
            dl = d * static_cast<float>(1 + 2 * ((ib32 & 1) ? (sc >> 4) : (sc & 15)));
            const uint8_t qh = b[66 + ib32];
            const uint8_t sg = b[74 + 4 * ib32 + l];
            const uint16_t qs2 = rd_u16(b + 2 + 8 * ib32 + 2 * l);
            const uint32_t g1 = s_u32_lut[(qs2 & 0xFFu) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = s_u32_lut[(qs2 >> 8)    | ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u)];
            w0 = static_cast<int32_t>((g1 ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            w1 = static_cast<int32_t>((g2 ^ s_xor[sg >> 4])  + s_add[sg >> 4]);
        } else if constexpr (QT == QT_IQ3_XXS) {
            const float d = rd_f16(b);
            const uint32_t aux32 = rd_u32(b + 66 + 4 * ib32);
            dl = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            const uint8_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
            const uint16_t qs2 = rd_u16(b + 2 + 8 * ib32 + 2 * l);
            w0 = static_cast<int32_t>((s_u32_lut[qs2 & 0xFFu] ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            w1 = static_cast<int32_t>((s_u32_lut[qs2 >> 8]    ^ s_xor[sg >> 4])  + s_add[sg >> 4]);
        } else if constexpr (QT == QT_IQ2_S) {
            const float d = rd_f16(b);
            const uint8_t sc = b[74 + ib32];
            dl = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
            const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
                | ((static_cast<uint32_t>(b[66 + ib32]) << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = s_u64_lut[gidx];
            const uint8_t sg = b[34 + 4 * ib32 + l];
            w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
        } else if constexpr (QT == QT_IQ2_XS) {
            const float d = rd_f16(b);
            const uint8_t sc = b[66 + ib32];
            dl = d * (0.5f + static_cast<float>((l < 2) ? (sc & 15) : (sc >> 4))) * 0.25f;
            const uint16_t q = rd_u16(b + 2 + 2 * lane);
            const uint64_t g64 = s_u64_lut[q & 511u];
            const uint8_t sg = s_ksigns[q >> 9];
            w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
        } else if constexpr (QT == QT_IQ2_XXS) {
            const float d = rd_f16(b);
            const uint32_t aux0 = rd_u32(b + 2 + 8 * ib32);
            const uint32_t aux1 = rd_u32(b + 6 + 8 * ib32);
            dl = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            const uint64_t g64 = s_u64_lut[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
            w0 = static_cast<int32_t>((static_cast<uint32_t>(g64) ^ s_xor[sg & 15u]) + s_add[sg & 15u]);
            w1 = static_cast<int32_t>((static_cast<uint32_t>(g64 >> 32) ^ s_xor[sg >> 4]) + s_add[sg >> 4]);
        } else if constexpr (QT == QT_IQ1_S) {
            const float d = rd_f16(b);
            const uint16_t qh = rd_u16(b + 34 + 2 * ib32);
            dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
            aux_ml = (qh & 0x8000u) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
            const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l])
                | (static_cast<uint32_t>((qh >> (3 * l)) & 7) << 8);
            const uint64_t g64 = iq1s_grid[gidx];
            w0 = static_cast<int32_t>(g64);
            w1 = static_cast<int32_t>(g64 >> 32);
        } else if constexpr (QT == QT_IQ1_M) {
            const uint16_t sc0 = rd_u16(b + 48), sc1 = rd_u16(b + 50), sc2 = rd_u16(b + 52), sc3 = rd_u16(b + 54);
            const uint16_t s16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            __half dh; __builtin_memcpy(&dh, &s16, 2);
            const float d = __half2float(dh);
            const uint16_t scv = rd_u16(b + 48 + 2 * (ib32 >> 1));
            const int sh = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
            dl = d * static_cast<float>(2 * ((scv >> sh) & 7) + 1);
            const uint8_t qh_b = b[32 + 2 * ib32 + (l >> 1)];
            const int qh_sh = 4 * (l & 1);
            const uint32_t gidx = static_cast<uint32_t>(b[4 * ib32 + l]) | (static_cast<uint32_t>((qh_b >> qh_sh) & 7) << 8);
            aux_ml = ((qh_b >> qh_sh) & 8) ? -SWIK_IQ1S_DELTA : SWIK_IQ1S_DELTA;
            const uint64_t g64 = iq1s_grid[gidx];
            w0 = static_cast<int32_t>(g64);
            w1 = static_cast<int32_t>(g64 >> 32);
        } else if constexpr (QT == QT_RP2_IQ1) {
            const uint16_t q16 = rd_u16(b + lane * 2);
            w0 = static_cast<int32_t>(
                ((q16 >> 0) & 3u) | (((q16 >> 2) & 3u) << 8) | (((q16 >> 4) & 3u) << 16) | (((q16 >> 6) & 3u) << 24));
            w1 = static_cast<int32_t>(
                ((q16 >> 8) & 3u) | (((q16 >> 10) & 3u) << 8) | (((q16 >> 12) & 3u) << 16) | (((q16 >> 14) & 3u) << 24));
            dl = rd_f16(b + 64 + (lane >> 1) * 2);
            aux_ml = ((rd_u32(b + 96) >> lane) & 1u) ? (-SWIK_IQ1S_DELTA - 1.0f) : (SWIK_IQ1S_DELTA - 1.0f);
        } else if constexpr (QT == QT_IQ4_XS) {
            const float d = rd_f16(b);
            const uint16_t sh = rd_u16(b + 2);
            const int ls = ((b[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (((sh >> (2 * ib32)) & 3) << 4);
            dl = d * static_cast<float>(ls - 32);
            const uint8_t* qs = b + 8 + 16 * ib32 + 8 * (l & 1);
            const int hi = (l >= 2) ? 4 : 0;
            const uint32_t p0 = rd_u32(qs) >> hi, p1 = rd_u32(qs + 4) >> hi;
            w0 = pack_i8x4(s_iq4nl[(p0>>0)&15], s_iq4nl[(p0>>8)&15], s_iq4nl[(p0>>16)&15], s_iq4nl[(p0>>24)&15]);
            w1 = pack_i8x4(s_iq4nl[(p1>>0)&15], s_iq4nl[(p1>>8)&15], s_iq4nl[(p1>>16)&15], s_iq4nl[(p1>>24)&15]);
        } else if constexpr (QT == QT_Q4_K) {
            const int j64 = lane >> 3, is_hi = (lane >> 2) & 1, hi = is_hi ? 4 : 0;
            uint8_t s_u8, m_u8;
            get_scale_min_k4(2 * j64 + is_hi, b + 4, s_u8, m_u8);
            dl = rd_f16(b) * static_cast<float>(s_u8);
            aux_ml = -rd_f16(b + 2) * static_cast<float>(m_u8);
            const uint8_t* q = b + 16 + 32 * j64 + 8 * l;
            w0 = static_cast<int32_t>((rd_u32(q)     >> hi) & 0x0F0F0F0Fu);
            w1 = static_cast<int32_t>((rd_u32(q + 4) >> hi) & 0x0F0F0F0Fu);
        } else if constexpr (QT == QT_Q2_K) {
            const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
            const uint8_t sc = b[n128 * 8 + j * 2 + half16];
            dl = rd_f16(b + 80) * static_cast<float>(sc & 0xF);
            aux_ml = -rd_f16(b + 82) * static_cast<float>(sc >> 4);
            const int shift = 2 * j;
            const uint8_t* q = b + 16 + n128 * 32 + half16 * 16 + sub8 * 8;
            w0 = static_cast<int32_t>((rd_u32(q)     >> shift) & 0x03030303u);
            w1 = static_cast<int32_t>((rd_u32(q + 4) >> shift) & 0x03030303u);
        } else if constexpr (QT == QT_Q3_K) {
            const int n128 = lane >> 4, j = (lane >> 2) & 3, half16 = (lane >> 1) & 1, sub8 = lane & 1;
            const int is = n128 * 8 + j * 2 + half16;
            const uint8_t sc_lo = (is < 8) ? (b[96 + is] & 0x0Fu) : ((b[96 + (is - 8)] >> 4) & 0x0Fu);
            const uint8_t sc_hi = (b[104 + (is & 3)] >> (2 * (is >> 2))) & 0x03u;
            dl = rd_f16(b + 108) * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);
            const int shift = 2 * j, h_shift = n128 * 4 + j;
            const uint8_t* q  = b + 32 + n128 * 32 + half16 * 16 + sub8 * 8;
            const uint8_t* hm = b + half16 * 16 + sub8 * 8;
            const uint32_t h0 = ((rd_u32(hm)     >> h_shift) & 0x01010101u) << 2;
            const uint32_t h1 = ((rd_u32(hm + 4) >> h_shift) & 0x01010101u) << 2;
            w0 = static_cast<int32_t>(((rd_u32(q)     >> shift) & 0x03030303u) | h0);
            w1 = static_cast<int32_t>(((rd_u32(q + 4) >> shift) & 0x03030303u) | h1);
        }

        // Reuse decoded w0, w1, dl across ALL MT tokens!
        const int q8_off = ib * 8 + ib32;
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < m_rem) {
                const Q81Block& qx = xq[static_cast<size_t>(m0 + t) * n_q8 + q8_off];
                const int2 x01 = *reinterpret_cast<const int2*>(&qx.q[2 * l]);
                int32_t dot = rdna4_sdot4(w1, x01.y, rdna4_sdot4(w0, x01.x, 0));
                if constexpr (QT == QT_Q4_K) {
                    acc[t] = fmaf(dl * qx.d, static_cast<float>(dot), acc[t]);
                    if (l == 0) acc[t] = fmaf(aux_ml, qx.s, acc[t]);
                } else if constexpr (QT == QT_Q2_K) {
                    const int32_t sx8 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0));
                    acc[t] = fmaf(qx.d, fmaf(dl, static_cast<float>(dot), aux_ml * static_cast<float>(sx8)), acc[t]);
                } else if constexpr (QT == QT_Q3_K) {
                    const int32_t sx8 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0));
                    acc[t] = fmaf(dl * qx.d, static_cast<float>(dot - (sx8 << 2)), acc[t]);
                } else if constexpr (QT == QT_IQ1_S || QT == QT_IQ1_M || QT == QT_RP2_IQ1) {
                    const int32_t sx8 = rdna4_sdot4(0x01010101, x01.y, rdna4_sdot4(0x01010101, x01.x, 0));
                    acc[t] = fmaf(dl * qx.d, fmaf(aux_ml, static_cast<float>(sx8), static_cast<float>(dot)), acc[t]);
                } else {
                    acc[t] = fmaf(dl * qx.d, static_cast<float>(dot), acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < m_rem) {
            const float sum = wave32_reduce_sum_q(acc[t]);
            if (lane == 0) y[static_cast<size_t>(m0 + t) * n + row] = sum;
        }
    }
}

template <int MT>
static int32_t dispatch_matmul_quant_q8_1_batch(
    const Q81Block* xq,
    const uint8_t*  w,
    float*          y,
    int32_t         ggml_type,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    hipStream_t     s
) {
    const dim3 block(256);
    const dim3 grid((n + 7) >> 3, (m + MT - 1) / MT);
    switch (ggml_type) {
        case QT_Q8_0:    hipLaunchKernelGGL((matmul_quant_q8_1_batch_q8_0_kernel<MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_Q2_0:    hipLaunchKernelGGL((matmul_quant_q8_1_batch_q2_0_kernel<MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_Q2_K:    hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_Q2_K, 84, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_Q3_K:    hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_Q3_K, 110, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_Q4_K:    hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_Q4_K, 144, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_IQ1_S:   hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_IQ1_S, 50, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_IQ1_M:   hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_IQ1_M, 56, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_IQ2_XXS: hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_IQ2_XXS, 66, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_IQ2_XS:  hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_IQ2_XS, 74, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_IQ2_S:   hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_IQ2_S, 82, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_IQ3_XXS: hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_IQ3_XXS, 98, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_IQ3_S:   hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_IQ3_S, 110, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_IQ4_XS:  hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_IQ4_XS, 136, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        case QT_RP2_IQ1: hipLaunchKernelGGL((matmul_quant_q8_1_batch256_kernel<QT_RP2_IQ1, 100, MT>), grid, block, 0, s, xq, w, y, m, n, k); break;
        default:         return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" {

int32_t my_hip_matmul_quant_q8_1_batch_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
) {
    const int blk_elems = quant_block_elems(ggml_type);
    const int blk_bytes = quant_block_bytes(ggml_type);
    if (blk_bytes <= 0 || m <= 0 || n <= 0 || k <= 0 || (k % blk_elems) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (m == 1) {
        return my_hip_matmul_quant_q8_1_f32(x_q8_1, w, y, ggml_type, n, k, stream);
    }
    const Q81Block* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (m <= 8) {
        return dispatch_matmul_quant_q8_1_batch<8>(xq, w, y, ggml_type, m, n, k, s);
    }
    return dispatch_matmul_quant_q8_1_batch<16>(xq, w, y, ggml_type, m, n, k, s);
}

int32_t my_hip_dequantize_row_f16(
    const uint8_t* src,
    uint16_t*      dst_f16,
    int32_t        ggml_type,
    int64_t        n_elems,
    void*          stream
) {
    const int blk_elems = quant_block_elems(ggml_type);
    const int blk_bytes = quant_block_bytes(ggml_type);
    if (blk_bytes <= 0 || n_elems <= 0 || (n_elems % blk_elems) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int64_t n_blocks = n_elems / blk_elems;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((n_blocks + 7) / 8));
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (ggml_type) {
        case QT_Q8_0:    hipLaunchKernelGGL(dequantize_q8_0_f16_kernel, grid, block, 0, s, src, dst_f16, n_blocks); break;
        case QT_Q2_0:    hipLaunchKernelGGL(dequantize_q2_0_f16_kernel, grid, block, 0, s, src, dst_f16, n_blocks); break;
        case QT_Q2_K:    hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_Q2_K, 84, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_Q3_K:    hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_Q3_K, 110, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_Q4_K:    hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_Q4_K, 144, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_IQ1_S:   hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ1_S, 50, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_IQ1_M:   hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ1_M, 56, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_IQ2_XXS: hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ2_XXS, 66, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_IQ2_XS:  hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ2_XS, 74, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_IQ2_S:   hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ2_S, 82, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_IQ3_XXS: hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ3_XXS, 98, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_IQ3_S:   hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ3_S, 110, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_IQ4_XS:  hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ4_XS, 136, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        case QT_RP2_IQ1: hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_RP2_IQ1, 100, false>), grid, block, 0, s, src, dst_f16, nullptr, n_blocks); break;
        default:         return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dequantize_row_i8_blk256(
    const uint8_t* src,
    int8_t*        dst_i8,
    float*         dst_scales,
    int32_t        ggml_type,
    int64_t        n_elems,
    void*          stream
) {
    if (n_elems <= 0 || (n_elems & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int64_t n_blocks = n_elems >> 8;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((n_blocks + 7) / 8));
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (ggml_type) {
        case QT_Q8_0:    hipLaunchKernelGGL(dequantize_q8_0_i8_blk256_kernel, grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_Q2_0:    hipLaunchKernelGGL(dequantize_q2_0_i8_blk256_kernel, grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_Q2_K:    hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_Q2_K, 84, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_Q3_K:    hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_Q3_K, 110, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_Q4_K:    hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_Q4_K, 144, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_IQ1_S:   hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ1_S, 50, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_IQ1_M:   hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ1_M, 56, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_IQ2_XXS: hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ2_XXS, 66, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_IQ2_XS:  hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ2_XS, 74, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_IQ2_S:   hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ2_S, 82, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_IQ3_XXS: hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ3_XXS, 98, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_IQ3_S:   hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ3_S, 110, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_IQ4_XS:  hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_IQ4_XS, 136, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        case QT_RP2_IQ1: hipLaunchKernelGGL((dequantize_256_f16_kernel<QT_RP2_IQ1, 100, true>), grid, block, 0, s, src, dst_i8, dst_scales, n_blocks); break;
        default:         return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_repack_quant(
    const uint8_t* src,
    uint8_t*       dst,
    int32_t        src_type,
    int32_t        dst_type,
    int32_t        n_rows,
    int32_t        k,
    void*          stream
) {
    if (n_rows <= 0 || k <= 0 || (k & 255) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int64_t total_blocks = static_cast<int64_t>(n_rows) * static_cast<int64_t>(k >> 8);
    hipLaunchKernelGGL(
        repack_quant_256_kernel,
        dim3(static_cast<unsigned int>((total_blocks + 255) / 256)),
        dim3(256),
        0,
        static_cast<hipStream_t>(stream),
        src, dst, src_type, dst_type, static_cast<int32_t>(total_blocks)
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
