// MXFP4 expert matrix-vector kernels for the NemoChonk MTP draft block.
//
// MTP experts are stored as GGML MXFP4 (type 39): one E8M0 byte followed by
// 16 bytes of packed E2M1 nibbles per 32-element block.  Values are the
// doubled E2M1 values used by llama.cpp and the scale conversion is the
// matching half-scale E8M0 conversion, so value = E2M1(nibble) * scale.
#include "kernels.h"
#include "nano_wave.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using nano_wave::lds_barrier;
using nano_wave::swap16;
using nano_wave::swap16f;
using nano_wave::swap_by8;
using nano_wave::swap_by8f;
using sb32::swap8;
using sb32::swap8f;

typedef float mtp_f4 __attribute__((ext_vector_type(4)));
typedef _Float16 mtp_h2 __attribute__((ext_vector_type(2)));

// Expert addresses come from a table of integers.  Naming the global address
// space keeps the compiler from emitting FLAT loads for them.
#define MTP_GLOBAL __attribute__((address_space(1)))

template <typename T>
__device__ __forceinline__ T mtp_load(uint64_t addr) {
    return *reinterpret_cast<const MTP_GLOBAL T*>(addr);
}

typedef uint32_t mtp_u4 __attribute__((ext_vector_type(4)));
typedef uint32_t mtp_u4_unaligned __attribute__((ext_vector_type(4), aligned(1)));

// Any byte address; gfx12 reads it with one unaligned 16-byte load.
__device__ __forceinline__ mtp_u4 mtp_load_codes(uint64_t addr) {
    return *reinterpret_cast<const MTP_GLOBAL mtp_u4_unaligned*>(addr);
}

__device__ __forceinline__ float mtp_relu_sqr(float x) {
    // Matches NemoChonk main/shared-expert activation: relu(16 * tanh(x / 16))^2.
    const float y = 16.0f * tanhf(x * 0.0625f);
    const float r = y > 0.0f ? y : 0.0f;
    return r * r;
}

__device__ __forceinline__ float mtp_e8m0_half(uint32_t e) {
    return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}

__device__ __forceinline__ uint32_t mtp_byte_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    const uint64_t table = (static_cast<uint64_t>(hi) << 32) | lo;
    uint32_t r = 0;
    for (int32_t i = 0; i < 4; ++i) {
        r |= static_cast<uint32_t>((table >> (8 * ((sel >> (8 * i)) & 7))) & 0xFF) << (8 * i);
    }
    return r;
#endif
}

// High bytes of the FP16 values of four E2M1 nibbles, one nibble per byte of
// `nibbles`.  The doubled values 0, 1, 2, 3, 4, 6, 8, 12 are FP16 numbers with
// a zero low byte, so eight table bytes hold them all and the table fits the
// two sources of one v_perm_b32.  Bit 3 of a nibble is the sign.
__device__ __forceinline__ uint32_t mtp_decode4(uint32_t nibbles) {
    const uint32_t mag =
        mtp_byte_perm(0x4A484644u, 0x42403C00u, nibbles & 0x07070707u);
    return mag | ((nibbles & 0x08080808u) << 4);
}

// Emits nothing, but keeps the decode of `w` behind the block that produced
// `prev`.  Decoding all loaded blocks at once would not fit the registers.
__device__ __forceinline__ mtp_u4 mtp_after(mtp_u4 w, float prev) {
#if defined(SB32_GFX12_ASM)
    asm("" : "+v"(w) : "v"(prev));
#else
    (void)prev;
#endif
    return w;
}

// Weights at positions 4k .. 4k + 3 (low nibbles) and 16 + 4k .. (high ones).
// `s` runs over j = 0 .. 15 as w[j] x[j], w[16 + j] x[16 + j].
__device__ __forceinline__ float mtp_block_dot(mtp_u4 w, const mtp_f4 (&x)[8]) {
    float s = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const uint32_t lo = mtp_decode4(w[k] & 0x0F0F0F0Fu);
        const uint32_t hi = mtp_decode4((w[k] >> 4) & 0x0F0F0F0Fu);
        const mtp_h2 lo_even = __builtin_bit_cast(mtp_h2, (lo << 8) & 0xFF00FF00u);
        const mtp_h2 lo_odd = __builtin_bit_cast(mtp_h2, lo & 0xFF00FF00u);
        const mtp_h2 hi_even = __builtin_bit_cast(mtp_h2, (hi << 8) & 0xFF00FF00u);
        const mtp_h2 hi_odd = __builtin_bit_cast(mtp_h2, hi & 0xFF00FF00u);
        const mtp_f4 xl = x[k];
        const mtp_f4 xh = x[4 + k];
        s = fmaf(static_cast<float>(lo_even[0]), xl[0], s);
        s = fmaf(static_cast<float>(hi_even[0]), xh[0], s);
        s = fmaf(static_cast<float>(lo_odd[0]), xl[1], s);
        s = fmaf(static_cast<float>(hi_odd[0]), xh[1], s);
        s = fmaf(static_cast<float>(lo_even[1]), xl[2], s);
        s = fmaf(static_cast<float>(hi_even[1]), xh[2], s);
        s = fmaf(static_cast<float>(lo_odd[1]), xl[3], s);
        s = fmaf(static_cast<float>(hi_odd[1]), xh[3], s);
    }
    return s;
}

constexpr int32_t kMtpBlock = 256;
constexpr int32_t kMtpWaveRows = 16;
constexpr int32_t kMtpBlockRows = kMtpBlock / 32 * kMtpWaveRows;

// A wave computes 16 neighboring output rows of one expert.  Lane l owns the
// blocks l, l + 32, ... of a row and keeps the inputs of `kSteps` of them in
// registers for all its rows, so inputs are read once per wave instead of once
// per row, and eight weight blocks per lane are in flight.  `table[id]` points
// at the expert's first row; a row is n_blocks 17-byte MXFP4 blocks.
template <int32_t kSteps>
__global__ __launch_bounds__(256) void nano_mtp_mxfp4_dot_kernel(
    const float* __restrict__ x,
    const uint64_t* __restrict__ table,
    const uint32_t* __restrict__ ids,
    float* __restrict__ out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t relu_sqr,
    int32_t x_expert_stride
) {
    constexpr int32_t kBatch = 8 / kSteps;
    static_assert(kMtpWaveRows % kBatch == 0);
    const int32_t lane = threadIdx.x & 31;
    const int32_t first =
        blockIdx.x * kMtpBlockRows + (threadIdx.x >> 5) * kMtpWaveRows;
    const int32_t expert = blockIdx.y;
    if (expert >= used || first >= rows) {
        return;
    }
    const uint64_t row_bytes = static_cast<uint64_t>(n_blocks) * 17u;
    const uint64_t base = table[ids[expert]] + first * row_bytes;
    const uint64_t x_base = reinterpret_cast<uint64_t>(
        x + static_cast<size_t>(expert) * static_cast<size_t>(x_expert_stride));

    float sum[kMtpWaveRows];
#pragma unroll
    for (int32_t r = 0; r < kMtpWaveRows; ++r) {
        sum[r] = 0.0f;
    }
    for (int32_t group = 0; group < n_blocks; group += 32 * kSteps) {
        // Lanes past the end of the row read its first block and drop it.
        int32_t block[kSteps];
        bool valid[kSteps];
        mtp_f4 xv[kSteps][8];
#pragma unroll
        for (int32_t s = 0; s < kSteps; ++s) {
            const int32_t b = group + 32 * s + lane;
            valid[s] = b < n_blocks;
            block[s] = valid[s] ? b : 0;
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                xv[s][j] = mtp_load<mtp_f4>(x_base + block[s] * 128u + j * 16);
            }
        }
        for (int32_t r0 = 0; r0 < kMtpWaveRows && first + r0 < rows; r0 += kBatch) {
            uint32_t scale[kBatch][kSteps];
            mtp_u4 codes[kBatch][kSteps];
#pragma unroll
            for (int32_t r = 0; r < kBatch; ++r) {
                const int32_t row = first + r0 + r < rows ? r0 + r : r0;
                const uint64_t at = base + row * row_bytes;
#pragma unroll
                for (int32_t s = 0; s < kSteps; ++s) {
                    scale[r][s] = mtp_load<uint8_t>(at + block[s] * 17u);
                    codes[r][s] = mtp_load_codes(at + block[s] * 17u + 1u);
                }
            }
            float prev = 0.0f;
#pragma unroll
            for (int32_t r = 0; r < kBatch; ++r) {
#pragma unroll
                for (int32_t s = 0; s < kSteps; ++s) {
                    const mtp_u4 w = mtp_after(codes[r][s], prev);
                    const float dot = mtp_block_dot(w, xv[s]);
                    const float next = fmaf(dot, mtp_e8m0_half(scale[r][s]), sum[r0 + r]);
                    prev = valid[s] ? next : sum[r0 + r];
                    sum[r0 + r] = prev;
                }
            }
        }
    }

    // Wave totals; lane r then finishes and stores row r.
    float mine = 0.0f;
#pragma unroll
    for (int32_t r = 0; r < kMtpWaveRows; ++r) {
        const float total = nano_wave::sum_wave_16_to_1(sum[r]);
        mine = lane == r ? total : mine;
    }
    if (lane < kMtpWaveRows && first + lane < rows) {
        if (relu_sqr != 0) {
            mine = mtp_relu_sqr(mine);
        }
        out[static_cast<size_t>(expert) * static_cast<size_t>(rows) + first + lane] = mine;
    }
}

// Lane i handles choice i; the sum still runs in choice order.
__global__ void __launch_bounds__(32) nano_mtp_combine_weights_kernel(
    const float* __restrict__ probs,
    float* __restrict__ weights,
    int32_t used,
    int32_t do_norm,
    float scale
) {
    const int32_t lane = threadIdx.x;
    const float p = lane < used ? probs[lane] : 0.0f;
    float sum = 0.0f;
    if (do_norm) {
        for (int32_t i = 0; i < used; ++i) {
            sum += sb32::lane_value(p, i);
        }
    }
    const float denom = (do_norm && sum > 0.0f) ? sum : 1.0f;
    if (lane < used) {
        weights[lane] = (p / denom) * scale;
    }
}

constexpr int32_t kArgmaxBlock = 1024;
constexpr int32_t kArgmaxWaves = kArgmaxBlock / 32;
constexpr int32_t kArgmaxRun = 512;  // logits one wave reads per step

struct MtpTop2 {
    float   v1;
    int32_t i1;
    float   v2;
};

// Best two of 32 lanes: highest value, lowest index on ties, and the largest
// of everything else.
__device__ __forceinline__ MtpTop2 mtp_wave_top2(MtpTop2 t) {
    MtpTop2 r;
    float m = t.v1;
    m = fmaxf(m, swap16f(m));
    m = fmaxf(m, swap_by8f(m));
    m = fmaxf(m, swap8f<4>(m));
    m = fmaxf(m, swap8f<2>(m));
    r.v1 = fmaxf(m, swap8f<1>(m));
    uint32_t i = t.v1 == r.v1 ? static_cast<uint32_t>(t.i1) : 0x7FFFFFFFu;
    uint32_t o = swap16(i);
    i = o < i ? o : i;
    o = swap_by8(i);
    i = o < i ? o : i;
    o = swap8<4>(i);
    i = o < i ? o : i;
    o = swap8<2>(i);
    i = o < i ? o : i;
    o = swap8<1>(i);
    r.i1 = static_cast<int32_t>(o < i ? o : i);
    float s = (t.v1 == r.v1 && t.i1 == r.i1) ? t.v2 : t.v1;
    s = fmaxf(s, swap16f(s));
    s = fmaxf(s, swap_by8f(s));
    s = fmaxf(s, swap8f<4>(s));
    s = fmaxf(s, swap8f<2>(s));
    r.v2 = fmaxf(s, swap8f<1>(s));
    return r;
}

__global__ void __launch_bounds__(1024) nano_mtp_argmax_top2_kernel(
    const float* __restrict__ logits,
    int32_t n,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_margin
) {
    __shared__ float s_v1[kArgmaxWaves];
    __shared__ int32_t s_i1[kArgmaxWaves];
    __shared__ float s_v2[kArgmaxWaves];

    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t wave = tid >> 5;
    MtpTop2 best = {-INFINITY, 0, -INFINITY};
    for (int32_t base = wave * kArgmaxRun; base < n; base += kArgmaxWaves * kArgmaxRun) {
        // Each lane sees its 16 logits in ascending index order.
        float v[16];
        if (base + kArgmaxRun <= n) {
            const uint64_t at = reinterpret_cast<uint64_t>(logits + base) + lane * 16;
            mtp_f4 g[4];
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                g[j] = mtp_load<mtp_f4>(at + j * 512);
            }
#pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                v[i] = g[i >> 2][i & 3];
            }
        } else {
#pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                const int32_t at = base + 128 * (i >> 2) + 4 * lane + (i & 3);
                v[i] = logits[at < n ? at : n - 1];
            }
#pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                const int32_t at = base + 128 * (i >> 2) + 4 * lane + (i & 3);
                v[i] = at < n ? v[i] : -INFINITY;
            }
        }
        float m = v[0];
#pragma unroll
        for (int32_t i = 1; i < 16; ++i) {
            m = fmaxf(m, v[i]);
        }
        // After the first steps hardly any lane gets past this test.
        if (m > best.v2) {
#pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                const bool first = v[i] > best.v1;
                const bool second = v[i] > best.v2;
                best.v2 = first ? best.v1 : (second ? v[i] : best.v2);
                best.i1 = first ? base + 128 * (i >> 2) + 4 * lane + (i & 3) : best.i1;
                best.v1 = first ? v[i] : best.v1;
            }
        }
    }
    best = mtp_wave_top2(best);
    if (lane == 0) {
        s_v1[wave] = best.v1;
        s_i1[wave] = best.i1;
        s_v2[wave] = best.v2;
    }
    lds_barrier();
    if (wave != 0) {
        return;
    }
    best = mtp_wave_top2({s_v1[lane], s_i1[lane], s_v2[lane]});
    if (tid == 0) {
        out_id[0] = best.i1;
        out_margin[0] = (n >= 2 && isfinite(best.v1) && isfinite(best.v2))
            ? (best.v1 - best.v2) : 0.0f;
    }
}

} // namespace

extern "C" {

int32_t my_hip_nano_mtp_mxfp4_expert_dot_f32(
    const float* x,
    const uint64_t* table,
    const uint32_t* ids,
    float* out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t relu_sqr,
    int32_t x_expert_stride,
    void* stream
) {
    if (x == nullptr || table == nullptr || ids == nullptr || out == nullptr ||
        used <= 0 || rows <= 0 || n_blocks <= 0 || x_expert_stride < 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    auto* kernel = n_blocks <= 32 ? nano_mtp_mxfp4_dot_kernel<1>
                 : n_blocks <= 64 ? nano_mtp_mxfp4_dot_kernel<2>
                                  : nano_mtp_mxfp4_dot_kernel<4>;
    hipLaunchKernelGGL(
        kernel,
        dim3((rows + kMtpBlockRows - 1) / kMtpBlockRows, used),
        dim3(kMtpBlock),
        0,
        static_cast<hipStream_t>(stream),
        x,
        table,
        ids,
        out,
        used,
        rows,
        n_blocks,
        relu_sqr,
        x_expert_stride
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_mtp_combine_weights_f32(
    const float* probs,
    float* weights,
    int32_t used,
    int32_t do_norm,
    float scale,
    void* stream
) {
    if (probs == nullptr || weights == nullptr || used <= 0 || used > 32) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_mtp_combine_weights_kernel,
        dim3(1),
        dim3(32),
        0,
        static_cast<hipStream_t>(stream),
        probs,
        weights,
        used,
        do_norm,
        scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_mtp_argmax_top2_f32(
    const float* logits,
    int32_t n,
    int32_t* out_id,
    float* out_margin,
    void* stream
) {
    if (logits == nullptr || out_id == nullptr || out_margin == nullptr || n <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_mtp_argmax_top2_kernel,
        dim3(1),
        dim3(kArgmaxBlock),
        0,
        static_cast<hipStream_t>(stream),
        logits,
        n,
        out_id,
        out_margin
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
