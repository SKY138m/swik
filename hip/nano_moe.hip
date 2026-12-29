// NemoChonk (Nano) routed-expert kernels.
//
// The expert up/down projections follow the CPU reference's Q8_K integer
// rules exactly: every 256-element activation block is quantized to Q8_K and
// each weight row is reduced by one thread in increasing block order, so the
// f32 accumulation order matches `src/nano/quant.rs::dot_row_q8k`.
//
// The expert bytes live in per-layer VRAM slot pools.  Kernels never receive
// direct expert addresses; they receive a [n_expert] table of slot addresses
// and the layer's selected expert ids.  This keeps kernel arguments stable if
// a slot is reused later.

#include "kernels.h"
#include "quant_tables.h"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#pragma clang fp contract(off)

namespace {

constexpr int32_t kQ8K = 256;
constexpr int32_t kQ8KBlockBytes = 260; // float d + int8 qs[256]
constexpr int32_t kMaxExperts = 512;

// Same formula as nano_relu_sqr in nano.hip.  The fused kernel below computes
// the activation in registers/shared memory instead of writing a separate F32
// activation tensor to VRAM and reading it back for Q8_K quantization.
__device__ __forceinline__ float nano_moe_relu_sqr(float x) {
    const float y = 16.0f * tanhf(x * 0.0625f);
    const float r = y > 0.0f ? y : 0.0f;
    return r * r;
}

// GGML type ids used by routed experts.
constexpr int32_t kIQ2XXS = 16;
constexpr int32_t kIQ2XS = 17;
constexpr int32_t kIQ3XXS = 18;
constexpr int32_t kIQ3S = 21;
constexpr int32_t kIQ2S = 22;
constexpr int32_t kIQ1M = 29;

__device__ __forceinline__ uint16_t rd_u16(const uint8_t* p, int32_t off) {
    const uint8_t* q = p + off;
    return static_cast<uint16_t>(q[0]) |
           (static_cast<uint16_t>(q[1]) << 8);
}

__device__ __forceinline__ uint32_t rd_u32(const uint8_t* p, int32_t off) {
    const uint8_t* q = p + off;
    return static_cast<uint32_t>(q[0]) |
           (static_cast<uint32_t>(q[1]) << 8) |
           (static_cast<uint32_t>(q[2]) << 16) |
           (static_cast<uint32_t>(q[3]) << 24);
}

// Same bit-level IEEE binary16 -> binary32 conversion as the CPU reference,
// including subnormals, infinities and NaN payloads.
__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
    const uint32_t exp = (bits >> 10) & 0x1f;
    const uint32_t mant = bits & 0x3ff;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ffu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1f) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    return __uint_as_float(out);
}

__device__ __forceinline__ int32_t signed_mag(uint32_t mag, uint32_t signs, int bit) {
    const int32_t m = static_cast<int32_t>(mag);
    return (signs & (1u << bit)) ? -m : m;
}

__device__ __forceinline__ float dot_block_iq2xxs(
    const uint8_t* b,
    const int8_t* q8,
    float dx
) {
    const float d = __fmul_rn(f16_bits_to_f32(rd_u16(b, 0)), dx);
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int off = 2 + 8 * ib32;
        const uint32_t aux0 = rd_u32(b, off);
        const uint32_t aux1 = rd_u32(b, off + 4);
        const int32_t ls = 2 * static_cast<int32_t>(aux1 >> 28) + 1;
        int32_t sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq2xxs_grid[(aux0 >> (8 * l)) & 0xffu];
            const uint32_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            const int base = ib32 * 32 + l * 8;
            for (int j = 0; j < 8; ++j) {
                const uint32_t gv = static_cast<uint32_t>((g >> (8 * j)) & 0xffu);
                sumi += signed_mag(gv, signs, j) *
                        static_cast<int32_t>(q8[base + j]);
            }
        }
        bsum += sumi * ls;
    }
    return __fmul_rn(d, static_cast<float>(bsum));
}

__device__ __forceinline__ float dot_block_iq2xs(
    const uint8_t* b,
    const int8_t* q8,
    float dx
) {
    const float d = __fmul_rn(f16_bits_to_f32(rd_u16(b, 0)), dx);
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = b[66 + ib32];
        const int32_t ls1 = 2 * static_cast<int32_t>(sc & 15) + 1;
        const int32_t ls2 = 2 * static_cast<int32_t>(sc >> 4) + 1;
        int32_t sumi1 = 0;
        int32_t sumi2 = 0;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = rd_u16(b, 2 + 2 * (4 * ib32 + l));
            const uint64_t g = iq2xs_grid[static_cast<uint32_t>(q & 511)];
            const uint32_t signs = ksigns_iq2xs[static_cast<uint32_t>(q >> 9)];
            const int base = ib32 * 32 + l * 8;
            int32_t sumi = 0;
            for (int j = 0; j < 8; ++j) {
                const uint32_t gv = static_cast<uint32_t>((g >> (8 * j)) & 0xffu);
                sumi += signed_mag(gv, signs, j) *
                        static_cast<int32_t>(q8[base + j]);
            }
            if (l < 2) {
                sumi1 += sumi;
            } else {
                sumi2 += sumi;
            }
        }
        bsum += ls1 * sumi1 + ls2 * sumi2;
    }
    return __fmul_rn(d, static_cast<float>(bsum));
}

__device__ __forceinline__ float dot_block_iq2s(
    const uint8_t* b,
    const int8_t* q8,
    float dx
) {
    const float d = __fmul_rn(f16_bits_to_f32(rd_u16(b, 0)), dx);
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = b[74 + ib32];
        const int32_t ls1 = 1 + 2 * static_cast<int32_t>(sc & 15);
        const int32_t ls2 = 1 + 2 * static_cast<int32_t>(sc >> 4);
        const uint8_t qh = b[66 + ib32];
        int32_t sumi1 = 0;
        int32_t sumi2 = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t gidx = static_cast<uint32_t>(b[2 + 4 * ib32 + l]) |
                ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = iq2s_grid[gidx];
            const uint32_t signs = b[34 + 4 * ib32 + l];
            const int base = ib32 * 32 + l * 8;
            int32_t sumi = 0;
            for (int j = 0; j < 8; ++j) {
                const uint32_t gv = static_cast<uint32_t>((g >> (8 * j)) & 0xffu);
                sumi += signed_mag(gv, signs, j) *
                        static_cast<int32_t>(q8[base + j]);
            }
            if (l < 2) {
                sumi1 += sumi;
            } else {
                sumi2 += sumi;
            }
        }
        bsum += ls1 * sumi1 + ls2 * sumi2;
    }
    return __fmul_rn(d, static_cast<float>(bsum));
}

__device__ __forceinline__ float dot_block_iq3xxs(
    const uint8_t* b,
    const int8_t* q8,
    float dx
) {
    const float d = __fmul_rn(f16_bits_to_f32(rd_u16(b, 0)), dx);
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux = rd_u32(b, 66 + 4 * ib32);
        const int32_t ls = 2 * static_cast<int32_t>(aux >> 28) + 1;
        int32_t sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t g1 = iq3xxs_grid[b[2 + 8 * ib32 + 2 * l]];
            const uint32_t g2 = iq3xxs_grid[b[2 + 8 * ib32 + 2 * l + 1]];
            const int base = ib32 * 32 + l * 8;
            for (int j = 0; j < 4; ++j) {
                const uint32_t v1 = (g1 >> (8 * j)) & 0xffu;
                const uint32_t v2 = (g2 >> (8 * j)) & 0xffu;
                sumi += signed_mag(v1, signs, j) *
                        static_cast<int32_t>(q8[base + j]);
                sumi += signed_mag(v2, signs, j + 4) *
                        static_cast<int32_t>(q8[base + j + 4]);
            }
        }
        bsum += sumi * ls;
    }
    return __fmul_rn(d, static_cast<float>(bsum));
}

__device__ __forceinline__ float dot_block_iq3s(
    const uint8_t* b,
    const int8_t* q8,
    float dx
) {
    const float d = __fmul_rn(f16_bits_to_f32(rd_u16(b, 0)), dx);
    int32_t bsum = 0;
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t sc = b[106 + pair];
        const int32_t ls1 = 2 * static_cast<int32_t>(sc & 15) + 1;
        const int32_t ls2 = 2 * static_cast<int32_t>(sc >> 4) + 1;
        for (int half = 0; half < 2; ++half) {
            const int32_t ls = (half == 0) ? ls1 : ls2;
            const uint8_t qh = b[66 + 2 * pair + half];
            const int qs_off = 2 + 16 * pair + 8 * half;
            const int signs_off = 74 + 8 * pair + 4 * half;
            const int q8_off = 64 * pair + 32 * half;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t signs = b[signs_off + l];
                const uint32_t g1_idx = static_cast<uint32_t>(b[qs_off + 2 * l]) |
                    ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u);
                const uint32_t g2_idx = static_cast<uint32_t>(b[qs_off + 2 * l + 1]) |
                    ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u);
                const uint32_t g1 = iq3s_grid[g1_idx];
                const uint32_t g2 = iq3s_grid[g2_idx];
                const int base = q8_off + l * 8;
                for (int j = 0; j < 4; ++j) {
                    const uint32_t v1 = (g1 >> (8 * j)) & 0xffu;
                    const uint32_t v2 = (g2 >> (8 * j)) & 0xffu;
                    sumi += signed_mag(v1, signs, j) *
                            static_cast<int32_t>(q8[base + j]);
                    sumi += signed_mag(v2, signs, j + 4) *
                            static_cast<int32_t>(q8[base + j + 4]);
                }
            }
            bsum += sumi * ls;
        }
    }
    return __fmul_rn(d, static_cast<float>(bsum));
}

__device__ __forceinline__ float dot_block_iq1m(
    const uint8_t* b,
    const int8_t* q8,
    float dx
) {
    const uint16_t sc[4] = {
        rd_u16(b, 48),
        rd_u16(b, 50),
        rd_u16(b, 52),
        rd_u16(b, 54),
    };
    const uint16_t s16 = (sc[0] >> 12) |
        ((sc[1] >> 8) & 0x00f0u) |
        ((sc[2] >> 4) & 0x0f00u) |
        (sc[3] & 0xf000u);
    const float d = __fmul_rn(f16_bits_to_f32(s16), dx);
    int32_t sumi1 = 0;
    int32_t sumi2 = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t qh0 = b[32 + 2 * ib];
        const uint8_t qh1 = b[32 + 2 * ib + 1];
        const int32_t delta[4] = {
            (qh0 & 0x08u) ? -1 : 1,
            (qh0 & 0x80u) ? -1 : 1,
            (qh1 & 0x08u) ? -1 : 1,
            (qh1 & 0x80u) ? -1 : 1,
        };
        const uint8_t qh_bytes[2] = { qh0, qh1 };
        int32_t sum1[2] = { 0, 0 };
        int32_t sum2[2] = { 0, 0 };
        for (int l = 0; l < 4; ++l) {
            const uint16_t gidx = static_cast<uint16_t>(b[4 * ib + l]) |
                (((static_cast<uint16_t>(qh_bytes[l / 2]) << (8 - 4 * (l % 2))) & 0x700u));
            const uint64_t g = iq1s_grid[gidx];
            const int base = ib * 32 + l * 8;
            int32_t lsum1 = 0;
            int32_t lsum2 = 0;
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>((g >> (8 * j)) & 0xffu);
                const int32_t qv = static_cast<int32_t>(q8[base + j]);
                lsum1 += qv * static_cast<int32_t>(gv);
                lsum2 += qv;
            }
            sum1[l / 2] += lsum1;
            sum2[l / 2] += lsum2 * delta[l];
        }
        const uint16_t scv = sc[ib / 2];
        const int sh = 6 * (ib % 2);
        const int32_t ls1 = 2 * static_cast<int32_t>((scv >> sh) & 7) + 1;
        const int32_t ls2 = 2 * static_cast<int32_t>((scv >> (sh + 3)) & 7) + 1;
        sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
        sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
    }
    return __fmul_rn(
        d,
        __fadd_rn(
            static_cast<float>(sumi1),
            __fmul_rn(0.125f, static_cast<float>(sumi2))
        )
    );
}

__device__ __forceinline__ float dot_block(
    int32_t weight_type,
    const uint8_t* b,
    const int8_t* q8,
    float dx
) {
    switch (weight_type) {
        case kIQ2XXS: return dot_block_iq2xxs(b, q8, dx);
        case kIQ2XS:  return dot_block_iq2xs(b, q8, dx);
        case kIQ3XXS: return dot_block_iq3xxs(b, q8, dx);
        case kIQ3S:   return dot_block_iq3s(b, q8, dx);
        case kIQ2S:   return dot_block_iq2s(b, q8, dx);
        case kIQ1M:   return dot_block_iq1m(b, q8, dx);
        default:      return 0.0f;
    }
}

__global__ void __launch_bounds__(256) nano_moe_quantize_q8k_kernel(
    const float* __restrict__ x,
    uint8_t* __restrict__ out,
    int32_t n_blocks
) {
    const int32_t block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= n_blocks) {
        return;
    }
    const float* xb = x + static_cast<size_t>(block) * kQ8K;
    uint8_t* ob = out + static_cast<size_t>(block) * kQ8KBlockBytes;

    float max = 0.0f;
    float amax = 0.0f;
    for (int32_t i = 0; i < kQ8K; ++i) {
        const float v = xb[i];
        const float ax = fabsf(v);
        if (ax > amax) {
            amax = ax;
            max = v;
        }
    }
    if (amax == 0.0f) {
        *reinterpret_cast<uint32_t*>(ob) = 0u;
        for (int32_t i = 0; i < kQ8K; ++i) {
            ob[4 + i] = 0;
        }
        return;
    }
    const float iscale = __fdiv_rn(-127.0f, max);
    const float d = __fdiv_rn(1.0f, iscale);
    *reinterpret_cast<uint32_t*>(ob) = __float_as_uint(d);
    for (int32_t i = 0; i < kQ8K; ++i) {
        const float v = __fmul_rn(iscale, xb[i]);
        int32_t q = __float2int_rn(v);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        ob[4 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

// Task 17 routed fusion: relu-square then Q8_K quantization in one launch.
// One 256-thread block owns one 256-element Q8_K block.  The absolute-max
// reduction breaks ties by lower index, matching the serial scan's choice of
// the first maximum-abs element, so the Q8_K bytes are bitwise identical to
// the separate activation + quantization kernels.
__global__ void __launch_bounds__(256) nano_moe_relu_sqr_q8k_kernel(
    const float* __restrict__ x,
    uint8_t* __restrict__ out,
    int32_t n_blocks
) {
    const int32_t block = blockIdx.x;
    if (block >= n_blocks) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const float* xb = x + static_cast<size_t>(block) * kQ8K;
    uint8_t* ob = out + static_cast<size_t>(block) * kQ8KBlockBytes;

    __shared__ float s_act[kQ8K];
    __shared__ float s_ax[kQ8K];
    __shared__ float s_val[kQ8K];
    __shared__ int32_t s_idx[kQ8K];
    __shared__ float s_iscale;
    __shared__ int32_t s_zero;

    const float v = nano_moe_relu_sqr(xb[tid]);
    s_act[tid] = v;
    s_ax[tid] = fabsf(v);
    s_val[tid] = v;
    s_idx[tid] = tid;
    __syncthreads();
    for (int32_t stride = kQ8K >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int32_t other = tid + stride;
            const float ax_a = s_ax[tid];
            const float ax_b = s_ax[other];
            const int32_t idx_a = s_idx[tid];
            const int32_t idx_b = s_idx[other];
            if (ax_b > ax_a || (ax_b == ax_a && idx_b < idx_a)) {
                s_ax[tid] = ax_b;
                s_val[tid] = s_val[other];
                s_idx[tid] = idx_b;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float amax = s_ax[0];
        if (amax == 0.0f) {
            s_zero = 1;
            *reinterpret_cast<uint32_t*>(ob) = 0u;
        } else {
            s_zero = 0;
            const float iscale = __fdiv_rn(-127.0f, s_val[0]);
            s_iscale = iscale;
            *reinterpret_cast<uint32_t*>(ob) =
                __float_as_uint(__fdiv_rn(1.0f, iscale));
        }
    }
    __syncthreads();
    if (s_zero) {
        ob[4 + tid] = 0;
        return;
    }
    const float qv = __fmul_rn(s_iscale, s_act[tid]);
    int32_t q = __float2int_rn(qv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    ob[4 + tid] = static_cast<uint8_t>(static_cast<int8_t>(q));
}

__global__ void __launch_bounds__(256) nano_moe_expert_dot_kernel(
    const uint8_t* __restrict__ q8_blocks,
    const uint64_t* __restrict__ table,
    const uint32_t* __restrict__ ids,
    float* __restrict__ out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t weight_type,
    int32_t block_bytes,
    int32_t down_offset,
    int32_t q8_choice_stride_blocks,
    uint64_t choice_mask
) {
    const int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t choice = blockIdx.y;
    if (choice >= used || row >= rows) {
        return;
    }
    // Masked experts are packed in increasing original-choice order.  A
    // single-bit test also keeps the full-choice path behaving as before.
    if (((choice_mask >> choice) & 1ull) == 0ull) {
        return;
    }
    const uint64_t lower_bits = (choice == 0)
        ? 0ull
        : ((1ull << choice) - 1ull);
    const int32_t packed_choice = __popcll(choice_mask & lower_bits);
    const uint64_t base = table[ids[choice]];
    if (base == 0) {
        out[static_cast<size_t>(packed_choice) * rows + row] = 0.0f;
        return;
    }
    const uint8_t* matrix =
        reinterpret_cast<const uint8_t*>(base) + static_cast<size_t>(down_offset);
    const size_t row_bytes = static_cast<size_t>(n_blocks) * block_bytes;
    const uint8_t* row_ptr = matrix + static_cast<size_t>(row) * row_bytes;
    // A zero stride means every expert choice shares the same Q8_K row; the
    // down product passes n_blocks so each packed choice has its own row.
    const uint8_t* q8_choice =
        q8_blocks + static_cast<size_t>(packed_choice) *
            static_cast<size_t>(q8_choice_stride_blocks) * kQ8KBlockBytes;

    float acc = 0.0f;
    for (int32_t ib = 0; ib < n_blocks; ++ib) {
        const uint8_t* b = row_ptr + static_cast<size_t>(ib) * block_bytes;
        const uint8_t* q8_block =
            q8_choice + static_cast<size_t>(ib) * kQ8KBlockBytes;
        const float dx = __uint_as_float(rd_u32(q8_block, 0));
        const int8_t* qs = reinterpret_cast<const int8_t*>(q8_block + 4);
        const float block = dot_block(weight_type, b, qs, dx);
        acc = __fadd_rn(acc, block);
    }
    if (weight_type == kIQ2XXS || weight_type == kIQ2XS || weight_type == kIQ2S) {
        acc = __fmul_rn(acc, 0.125f);
    } else if (weight_type == kIQ3XXS) {
        acc = __fmul_rn(acc, 0.25f);
    }
    out[static_cast<size_t>(packed_choice) * rows + row] = acc;
}

__global__ void nano_moe_flag_release_kernel(int32_t* flag, int32_t value) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(
            flag, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM
        );
    }
}

__global__ void __launch_bounds__(512) nano_moe_router_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ bias,
    float* __restrict__ topk_probs,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ logits_out,
    float* __restrict__ probs_out,
    int32_t n_embd,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits
) {
    extern __shared__ unsigned char smem_raw[];
    float* s_x = reinterpret_cast<float*>(smem_raw);
    float* s_sel = s_x + n_embd;
    float* s_prob = s_sel + n_expert;
    uint8_t* s_used = reinterpret_cast<uint8_t*>(s_prob + n_expert);

    const int32_t tid = threadIdx.x;
    for (int32_t i = tid; i < n_embd; i += blockDim.x) {
        s_x[i] = x[i];
    }
    __syncthreads();

    if (tid < n_expert) {
        const float* row = gate + static_cast<size_t>(tid) * n_embd;
        float acc = 0.0f;
        for (int32_t j = 0; j < n_embd; ++j) {
            acc = __fadd_rn(acc, __fmul_rn(row[j], s_x[j]));
        }
        const float e = expf(-acc);
        const float prob = __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
        const float sel = bias_on_logits
            ? __fadd_rn(acc, bias[tid])
            : __fadd_rn(prob, bias[tid]);
        s_prob[tid] = prob;
        s_sel[tid] = sel;
        s_used[tid] = 0;
        if (logits_out != nullptr) {
            logits_out[tid] = acc;
        }
        if (probs_out != nullptr) {
            probs_out[tid] = prob;
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int32_t t = 0; t < used; ++t) {
            int32_t best = -1;
            float best_score = -INFINITY;
            for (int32_t i = 0; i < n_expert; ++i) {
                if (s_used[i]) {
                    continue;
                }
                const float sc = s_sel[i];
                if (best < 0 || sc > best_score ||
                    (sc == best_score && i < best)) {
                    best = i;
                    best_score = sc;
                }
            }
            if (best < 0) {
                best = 0;
            }
            s_used[best] = 1;
            topk_ids[t] = static_cast<uint32_t>(best);
            topk_probs[t] = s_prob[best];
        }
    }
}

// Task 17 split router: one thread per expert across many blocks.  Each
// thread still accumulates j=0..n_embd-1 in the original __fadd_rn order,
// so logits and probabilities are bitwise identical to the single-block
// router.  The second launch performs the same deterministic top-k scan.
__global__ void __launch_bounds__(64) nano_moe_router_logits_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    float* __restrict__ logits,
    float* __restrict__ probs,
    int32_t n_embd,
    int32_t n_expert
) {
    extern __shared__ float s_x[];
    const int32_t tid = threadIdx.x;
    for (int32_t i = tid; i < n_embd; i += blockDim.x) {
        s_x[i] = x[i];
    }
    __syncthreads();

    const int32_t expert = blockIdx.x * blockDim.x + tid;
    if (expert >= n_expert) {
        return;
    }
    const float* row = gate + static_cast<size_t>(expert) * n_embd;
    float acc = 0.0f;
    // Load ahead in vectors while keeping the exact j=0..n_embd-1 FMA order.
    // Scalar loads here are latency-bound and leave most of the GPU's memory
    // bandwidth unused.
    const float4* row4 = reinterpret_cast<const float4*>(row);
    int32_t j = 0;
    for (; j + 16 <= n_embd; j += 16) {
        const int32_t q = j >> 2;
        const float4 a = row4[q];
        const float4 b = row4[q + 1];
        const float4 c = row4[q + 2];
        const float4 d = row4[q + 3];
        acc = __fadd_rn(acc, __fmul_rn(a.x, s_x[j]));
        acc = __fadd_rn(acc, __fmul_rn(a.y, s_x[j + 1]));
        acc = __fadd_rn(acc, __fmul_rn(a.z, s_x[j + 2]));
        acc = __fadd_rn(acc, __fmul_rn(a.w, s_x[j + 3]));
        acc = __fadd_rn(acc, __fmul_rn(b.x, s_x[j + 4]));
        acc = __fadd_rn(acc, __fmul_rn(b.y, s_x[j + 5]));
        acc = __fadd_rn(acc, __fmul_rn(b.z, s_x[j + 6]));
        acc = __fadd_rn(acc, __fmul_rn(b.w, s_x[j + 7]));
        acc = __fadd_rn(acc, __fmul_rn(c.x, s_x[j + 8]));
        acc = __fadd_rn(acc, __fmul_rn(c.y, s_x[j + 9]));
        acc = __fadd_rn(acc, __fmul_rn(c.z, s_x[j + 10]));
        acc = __fadd_rn(acc, __fmul_rn(c.w, s_x[j + 11]));
        acc = __fadd_rn(acc, __fmul_rn(d.x, s_x[j + 12]));
        acc = __fadd_rn(acc, __fmul_rn(d.y, s_x[j + 13]));
        acc = __fadd_rn(acc, __fmul_rn(d.z, s_x[j + 14]));
        acc = __fadd_rn(acc, __fmul_rn(d.w, s_x[j + 15]));
    }
    for (; j + 4 <= n_embd; j += 4) {
        const float4 a = row4[j >> 2];
        acc = __fadd_rn(acc, __fmul_rn(a.x, s_x[j]));
        acc = __fadd_rn(acc, __fmul_rn(a.y, s_x[j + 1]));
        acc = __fadd_rn(acc, __fmul_rn(a.z, s_x[j + 2]));
        acc = __fadd_rn(acc, __fmul_rn(a.w, s_x[j + 3]));
    }
    for (; j < n_embd; ++j) {
        acc = __fadd_rn(acc, __fmul_rn(row[j], s_x[j]));
    }
    const float e = expf(-acc);
    logits[expert] = acc;
    probs[expert] = __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
}

__global__ void __launch_bounds__(512) nano_moe_router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ probs,
    const float* __restrict__ bias,
    float* __restrict__ topk_probs,
    uint32_t* __restrict__ topk_ids,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits
) {
    __shared__ float s_probs[kMaxExperts];
    __shared__ float s_sel[kMaxExperts];
    __shared__ uint8_t s_used[kMaxExperts];
    __shared__ float s_best_score[kMaxExperts];
    __shared__ int32_t s_best_id[kMaxExperts];
    const int32_t tid = threadIdx.x;
    if (tid < n_expert) {
        const float sel = bias_on_logits
            ? __fadd_rn(logits[tid], bias[tid])
            : __fadd_rn(probs[tid], bias[tid]);
        s_sel[tid] = sel;
        s_probs[tid] = probs[tid];
        s_used[tid] = 0;
    }
    __syncthreads();
    for (int32_t t = 0; t < used; ++t) {
        const bool live = tid < n_expert && !s_used[tid];
        s_best_score[tid] = live ? s_sel[tid] : -INFINITY;
        s_best_id[tid] = live ? tid : 0x7fffffff;
        __syncthreads();
        for (int32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const int32_t other = tid + stride;
                const float os = s_best_score[other];
                const float cs = s_best_score[tid];
                const int32_t oi = s_best_id[other];
                const int32_t ci = s_best_id[tid];
                if (os > cs || (os == cs && oi < ci)) {
                    s_best_score[tid] = os;
                    s_best_id[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t best = s_best_id[0];
            s_used[best] = 1;
            topk_ids[t] = static_cast<uint32_t>(best);
            topk_probs[t] = s_probs[best];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) nano_moe_combine_kernel(
    const float* __restrict__ down,
    const float* __restrict__ weights,
    float* __restrict__ out,
    int32_t used,
    int32_t d
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) {
        return;
    }
    float acc = 0.0f;
    for (int32_t choice = 0; choice < used; ++choice) {
        const float v = down[static_cast<size_t>(choice) * d + i];
        acc = __fadd_rn(acc, __fmul_rn(v, weights[choice]));
    }
    out[i] = acc;
}

__global__ void __launch_bounds__(256) nano_moe_combine_split_kernel(
    const float* __restrict__ gpu_down,
    const float* __restrict__ cpu_down,
    const float* __restrict__ weights,
    float* __restrict__ out,
    uint64_t gpu_mask,
    int32_t used,
    int32_t d,
    int32_t* cpu_flag,
    int32_t expected_flag,
    int32_t max_spins,
    int32_t* status
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) {
        return;
    }
    const uint64_t all_bits = (used >= 64)
        ? ~0ull
        : ((1ull << used) - 1ull);
    const uint64_t cpu_mask = all_bits & ~gpu_mask;
    if (cpu_mask != 0ull) {
        int32_t spins = 0;
        while (__hip_atomic_load(
                   cpu_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM
               ) != expected_flag) {
            if (++spins > max_spins) {
                if (i == 0 && status != nullptr) {
                    __threadfence_system();
                    __hip_atomic_store(
                        status, -1, __ATOMIC_RELEASE,
                        __HIP_MEMORY_SCOPE_SYSTEM
                    );
                }
                return;
            }
        }
    }
    float acc = 0.0f;
    int32_t packed = 0;
    for (int32_t choice = 0; choice < used; ++choice) {
        float v;
        if ((gpu_mask >> choice) & 1ull) {
            v = gpu_down[static_cast<size_t>(packed) * d + i];
            ++packed;
        } else {
            v = cpu_down[static_cast<size_t>(choice) * d + i];
        }
        acc = __fadd_rn(acc, __fmul_rn(v, weights[choice]));
    }
    out[i] = acc;
}


// Batch helpers.  The router keeps the exact per-token scalar
// accumulation order of nano_moe_router_kernel; the gather/scatter/zero
// helpers support the grouped IU8 WMMA expert path.
__global__ void __launch_bounds__(512) nano_moe_router_batch_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ bias,
    float* __restrict__ topk_probs,
    uint32_t* __restrict__ topk_ids,
    int32_t tokens,
    int32_t n_embd,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits
) {
    const int32_t token = blockIdx.x;
    if (token >= tokens) return;
    extern __shared__ unsigned char smem_raw[];
    float* s_x = reinterpret_cast<float*>(smem_raw);
    float* s_sel = s_x + n_embd;
    float* s_prob = s_sel + n_expert;
    uint8_t* s_used = reinterpret_cast<uint8_t*>(s_prob + n_expert);

    const int32_t tid = threadIdx.x;
    const float* xt = x + static_cast<size_t>(token) * n_embd;
    for (int32_t i = tid; i < n_embd; i += blockDim.x) {
        s_x[i] = xt[i];
    }
    __syncthreads();

    if (tid < n_expert) {
        const float* row = gate + static_cast<size_t>(tid) * n_embd;
        float acc = 0.0f;
        for (int32_t j = 0; j < n_embd; ++j) {
            acc = __fadd_rn(acc, __fmul_rn(row[j], s_x[j]));
        }
        const float e = expf(-acc);
        const float prob = __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
        const float sel = bias_on_logits
            ? __fadd_rn(acc, bias[tid])
            : __fadd_rn(prob, bias[tid]);
        s_prob[tid] = prob;
        s_sel[tid] = sel;
        s_used[tid] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        float* out_probs = topk_probs + static_cast<size_t>(token) * used;
        uint32_t* out_ids = topk_ids + static_cast<size_t>(token) * used;
        for (int32_t t = 0; t < used; ++t) {
            int32_t best = -1;
            float best_score = -INFINITY;
            for (int32_t i = 0; i < n_expert; ++i) {
                if (s_used[i]) {
                    continue;
                }
                const float sc = s_sel[i];
                if (best < 0 || sc > best_score ||
                    (sc == best_score && i < best)) {
                    best = i;
                    best_score = sc;
                }
            }
            if (best < 0) {
                best = 0;
            }
            s_used[best] = 1;
            out_ids[t] = static_cast<uint32_t>(best);
            out_probs[t] = s_prob[best];
        }
    }
}

__global__ void __launch_bounds__(256) nano_moe_gather_rows_kernel(
    const float* __restrict__ src,
    const uint32_t* __restrict__ indices,
    float* __restrict__ dst,
    int32_t rows,
    int32_t cols
) {
    const int32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t row = blockIdx.y;
    if (row >= rows || col >= cols) return;
    const uint32_t src_row = indices[row];
    dst[static_cast<size_t>(row) * cols + col] =
        src[static_cast<size_t>(src_row) * cols + col];
}

__global__ void __launch_bounds__(256) nano_moe_scatter_add_scaled_rows_kernel(
    const float* __restrict__ src,
    const uint32_t* __restrict__ indices,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int32_t rows,
    int32_t cols
) {
    const int32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t row = blockIdx.y;
    if (row >= rows || col >= cols) return;
    const size_t out_off = static_cast<size_t>(indices[row]) * cols + col;
    dst[out_off] = __fadd_rn(
        dst[out_off],
        __fmul_rn(src[static_cast<size_t>(row) * cols + col], weights[row])
    );
}

__global__ void __launch_bounds__(256) nano_moe_zero_f32_kernel(
    float* __restrict__ out,
    int32_t n
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 0.0f;
}

} // namespace

extern "C" {

int32_t my_hip_nano_moe_relu_sqr_q8k_f32(
    const float* x,
    uint8_t* out,
    int32_t n_blocks,
    void* stream
) {
    if (n_blocks <= 0 || x == nullptr || out == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_moe_relu_sqr_q8k_kernel,
        dim3(n_blocks), dim3(256), 0, static_cast<hipStream_t>(stream),
        x, out, n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_quantize_q8k_f32(
    const float* x,
    uint8_t* out,
    int32_t n_blocks,
    void* stream
) {
    if (n_blocks <= 0 || x == nullptr || out == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((n_blocks + 255) / 256);
    hipLaunchKernelGGL(
        nano_moe_quantize_q8k_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, out, n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_expert_dot_f32(
    const uint8_t* q8_blocks,
    const uint64_t* table,
    const uint32_t* ids,
    float* out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t weight_type,
    int32_t block_bytes,
    int32_t down_offset,
    int32_t q8_choice_stride_blocks,
    void* stream
) {
    if (q8_blocks == nullptr || table == nullptr || ids == nullptr ||
        out == nullptr || used <= 0 || rows <= 0 || n_blocks <= 0 ||
        block_bytes <= 0 || down_offset < 0 ||
        q8_choice_stride_blocks < 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (weight_type != kIQ2XXS && weight_type != kIQ2XS &&
        weight_type != kIQ3XXS && weight_type != kIQ3S &&
        weight_type != kIQ2S && weight_type != kIQ1M) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (used > 64) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t choice_mask =
        (used == 64) ? ~0ull : ((1ull << used) - 1ull);
    const dim3 block(256);
    const dim3 grid((rows + 255) / 256, used);
    hipLaunchKernelGGL(
        nano_moe_expert_dot_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q8_blocks, table, ids, out, used, rows, n_blocks,
        weight_type, block_bytes, down_offset, q8_choice_stride_blocks,
        choice_mask
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_expert_dot_masked_f32(
    const uint8_t* q8_blocks,
    const uint64_t* table,
    const uint32_t* ids,
    float* out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t weight_type,
    int32_t block_bytes,
    int32_t down_offset,
    int32_t q8_choice_stride_blocks,
    uint64_t choice_mask,
    void* stream
) {
    if (q8_blocks == nullptr || table == nullptr || ids == nullptr ||
        out == nullptr || used <= 0 || used > 64 || rows <= 0 ||
        n_blocks <= 0 || block_bytes <= 0 || down_offset < 0 ||
        q8_choice_stride_blocks < 0 || choice_mask == 0ull) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (weight_type != kIQ2XXS && weight_type != kIQ2XS &&
        weight_type != kIQ3XXS && weight_type != kIQ3S &&
        weight_type != kIQ2S && weight_type != kIQ1M) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((rows + 255) / 256, used);
    hipLaunchKernelGGL(
        nano_moe_expert_dot_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q8_blocks, table, ids, out, used, rows, n_blocks,
        weight_type, block_bytes, down_offset, q8_choice_stride_blocks,
        choice_mask
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_router_f32(
    const float* x,
    const float* gate,
    const float* bias,
    float* topk_probs,
    uint32_t* topk_ids,
    float* logits_out,
    float* probs_out,
    int32_t n_embd,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits,
    void* stream
) {
    if (x == nullptr || gate == nullptr || bias == nullptr ||
        topk_probs == nullptr || topk_ids == nullptr ||
        n_embd <= 0 || n_expert <= 0 || n_expert > kMaxExperts ||
        used <= 0 || used > n_expert) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const size_t shared_bytes =
        (static_cast<size_t>(n_embd) + 2 * static_cast<size_t>(n_expert)) *
            sizeof(float) +
        static_cast<size_t>(n_expert);
    if (shared_bytes > 65536u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(n_expert);
    const dim3 grid(1);
    hipLaunchKernelGGL(
        nano_moe_router_kernel,
        grid, block, shared_bytes, static_cast<hipStream_t>(stream),
        x, gate, bias, topk_probs, topk_ids, logits_out, probs_out,
        n_embd, n_expert, used, bias_on_logits
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_router_logits_f32(
    const float* x,
    const float* gate,
    float* logits,
    float* probs,
    int32_t n_embd,
    int32_t n_expert,
    void* stream
) {
    if (x == nullptr || gate == nullptr || logits == nullptr ||
        probs == nullptr || n_embd <= 0 || (n_embd % 4) != 0 ||
        n_expert <= 0 ||
        n_expert > kMaxExperts) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const size_t shared_bytes = static_cast<size_t>(n_embd) * sizeof(float);
    if (shared_bytes > 65536u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int32_t threads = 64;
    const dim3 logits_grid((n_expert + threads - 1) / threads);
    hipLaunchKernelGGL(
        nano_moe_router_logits_kernel,
        logits_grid, dim3(threads), shared_bytes,
        static_cast<hipStream_t>(stream),
        x, gate, logits, probs, n_embd, n_expert
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_router_topk_f32(
    const float* logits,
    const float* probs,
    const float* bias,
    float* topk_probs,
    uint32_t* topk_ids,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits,
    void* stream
) {
    if (logits == nullptr || probs == nullptr || bias == nullptr ||
        topk_probs == nullptr || topk_ids == nullptr ||
        n_expert <= 0 || n_expert > kMaxExperts ||
        used <= 0 || used > n_expert) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    int32_t padded = 1;
    while (padded < n_expert) {
        padded <<= 1;
    }
    hipLaunchKernelGGL(
        nano_moe_router_topk_kernel,
        dim3(1), dim3(padded), 0, static_cast<hipStream_t>(stream),
        logits, probs, bias, topk_probs, topk_ids, n_expert, used,
        bias_on_logits
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_combine_f32(
    const float* down,
    const float* weights,
    float* out,
    int32_t used,
    int32_t d,
    void* stream
) {
    if (down == nullptr || weights == nullptr || out == nullptr ||
        used <= 0 || d <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((d + 255) / 256);
    hipLaunchKernelGGL(
        nano_moe_combine_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        down, weights, out, used, d
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_combine_split_f32(
    const float* gpu_down,
    const float* cpu_down,
    const float* weights,
    float* out,
    uint64_t gpu_mask,
    int32_t used,
    int32_t d,
    int32_t* cpu_flag,
    int32_t expected_flag,
    int32_t max_spins,
    int32_t* status,
    void* stream
) {
    if (cpu_down == nullptr || weights == nullptr || out == nullptr ||
        used <= 0 || used > 64 || d <= 0 || max_spins < 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t all_bits =
        (used == 64) ? ~0ull : ((1ull << used) - 1ull);
    if ((gpu_mask & ~all_bits) != 0ull) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if ((all_bits & ~gpu_mask) != 0ull && cpu_flag == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (gpu_mask != 0ull && gpu_down == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((d + 255) / 256);
    hipLaunchKernelGGL(
        nano_moe_combine_split_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        gpu_down, cpu_down, weights, out, gpu_mask, used, d,
        cpu_flag, expected_flag, max_spins, status
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_flag_release(
    int32_t* flag,
    int32_t value,
    void* stream
) {
    if (flag == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_moe_flag_release_kernel,
        dim3(1), dim3(1), 0, static_cast<hipStream_t>(stream),
        flag, value
    );
    return static_cast<int32_t>(hipGetLastError());
}


int32_t my_hip_nano_moe_router_batch_f32(
    const float* x,
    const float* gate,
    const float* bias,
    float* topk_probs,
    uint32_t* topk_ids,
    int32_t tokens,
    int32_t n_embd,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits,
    void* stream
) {
    if (x == nullptr || gate == nullptr || bias == nullptr ||
        topk_probs == nullptr || topk_ids == nullptr ||
        tokens <= 0 || n_embd <= 0 || n_expert <= 0 || n_expert > kMaxExperts ||
        used <= 0 || used > n_expert) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const size_t shared_bytes =
        (static_cast<size_t>(n_embd) + 2 * static_cast<size_t>(n_expert)) *
            sizeof(float) +
        static_cast<size_t>(n_expert);
    if (shared_bytes > 65536u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(n_expert);
    const dim3 grid(tokens);
    hipLaunchKernelGGL(
        nano_moe_router_batch_kernel,
        grid, block, shared_bytes, static_cast<hipStream_t>(stream),
        x, gate, bias, topk_probs, topk_ids, tokens, n_embd, n_expert,
        used, bias_on_logits
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_gather_rows_f32(
    const float* src,
    const uint32_t* indices,
    float* dst,
    int32_t rows,
    int32_t cols,
    void* stream
) {
    if (src == nullptr || indices == nullptr || dst == nullptr ||
        rows <= 0 || cols <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid(
        static_cast<unsigned int>((cols + 255) / 256),
        static_cast<unsigned int>(rows)
    );
    hipLaunchKernelGGL(
        nano_moe_gather_rows_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        src, indices, dst, rows, cols
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_scatter_add_scaled_rows_f32(
    const float* src,
    const uint32_t* indices,
    const float* weights,
    float* dst,
    int32_t rows,
    int32_t cols,
    void* stream
) {
    if (src == nullptr || indices == nullptr || weights == nullptr ||
        dst == nullptr || rows <= 0 || cols <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid(
        static_cast<unsigned int>((cols + 255) / 256),
        static_cast<unsigned int>(rows)
    );
    hipLaunchKernelGGL(
        nano_moe_scatter_add_scaled_rows_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        src, indices, weights, dst, rows, cols
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_moe_zero_f32(
    float* out,
    int32_t n,
    void* stream
) {
    if (out == nullptr || n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((n + 255) / 256));
    hipLaunchKernelGGL(
        nano_moe_zero_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        out, n
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
