// NemoChonk (Nano) sparse-attention kernels.
//
// The eight sparse-attention layers use one KV head with 256-wide K and V,
// and a four-head lightning indexer with 128-wide keys.  KV rows are kept in
// chunks of 4096 tokens, as FP16 or as FP8 (see KvRows).  A kernel receives a
// table of chunk addresses, so the Rust host can append chunks lazily without
// copying existing rows.
//
// The decode kernels are laid out around memory latency.  A wave requests
// many rows before it uses the first one, reads 16 bytes per lane, takes row
// addresses from shared memory instead of chasing the chunk table once per
// row, and moves values between lanes with DPP instead of ds_bpermute.  Every
// floating-point sum keeps a fixed order that depends only on the row itself,
// so a token gives the same bits alone and inside a verify batch.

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
using sb32::add_xor1f;
using sb32::add_xor2f;
using sb32::swap8f;

constexpr int32_t kKeyDim = 256;
constexpr int32_t kValDim = 256;
constexpr int32_t kIdxDim = 128;
constexpr int32_t kIndexerHeads = 4;
constexpr int32_t kTopK = 2048;
constexpr int32_t kMaxQueries = 16;

typedef uint32_t nsp_u2 __attribute__((ext_vector_type(2)));
typedef uint32_t nsp_u4 __attribute__((ext_vector_type(4)));
typedef float nsp_f2 __attribute__((ext_vector_type(2)));
typedef float nsp_f4 __attribute__((ext_vector_type(4)));
typedef int16_t nsp_s2 __attribute__((ext_vector_type(2)));
typedef _Float16 nsp_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 nsp_h8 __attribute__((ext_vector_type(8)));

// Addresses read from a chunk table reach the compiler as integers.  Naming
// the global address space keeps it from emitting FLAT loads, which also
// occupy the shared-memory counter.
#define NSP_GLOBAL __attribute__((address_space(1)))

template <typename T>
__device__ __forceinline__ T nsp_load(uint64_t addr) {
    return *reinterpret_cast<const NSP_GLOBAL T*>(addr);
}

template <typename T>
__device__ __forceinline__ uint64_t nsp_addr(const T* p) {
    return reinterpret_cast<uint64_t>(p);
}

// ---------------------------------------------------------------------------
// Cache rows.  FP16 rows are plain halves.  In FP8, 128 neighboring values
// share a power-of-two scale and are stored as E4M3 bytes (largest value 448).
// A chunk then holds the rows of all its tokens, followed by one byte per
// group: the f32 exponent field of 256 * scale.
//
// The bits of an E4M3 number, moved to the top of an FP16 mantissa and exponent,
// read as a number that is 256 times too small, so one multiplication by
// 256 * scale decodes a value.  That is exact, and the sums keep the order of the
// FP16 code: an FP8 cache gives the bits of an FP16 cache that holds the rounded
// values, as long as FP16 can hold them.
// ---------------------------------------------------------------------------
constexpr int32_t kGroup = 128;

template <bool kFp8, int32_t kDim>
struct KvRows {
    static constexpr int32_t kBytes = kFp8 ? kDim : kDim * 2;
    static constexpr int32_t kGroups = kDim / kGroup;

    // Address of the first exponent byte of row `off` (FP8 only).
    static __device__ __forceinline__ uint64_t exponents(
        uint64_t chunk, uint32_t off, int32_t chunk_shift
    ) {
        return chunk + (static_cast<uint64_t>(kBytes) << chunk_shift) + off * kGroups;
    }
};

// 256 * scale.  Exponent 255 marks a group with a NaN or an infinity: it gives
// infinity here, so no value of the group decodes to a finite number.
__device__ __forceinline__ float nsp_fp8_scale(uint32_t exponent) {
    return __uint_as_float(exponent << 23);
}

// The E4M3 bytes at bits 8 and 24 as two halves, not yet scaled.  The other
// bits of `v` do not matter.  The shift copies the sign into the top exponent
// bit, which the mask clears.
__device__ __forceinline__ nsp_h2 nsp_fp8_widen(uint32_t v) {
    const nsp_s2 x = __builtin_bit_cast(nsp_s2, v) >> static_cast<int16_t>(1);
    return __builtin_bit_cast(nsp_h2, __builtin_bit_cast(uint32_t, x) & 0xBF80BF80u);
}

__device__ __forceinline__ nsp_h8 nsp_fp8_decode(nsp_u2 v, float scale256) {
    const _Float16 scale = static_cast<_Float16>(scale256);
    const nsp_h2 a = nsp_fp8_widen(v.x << 8) * scale;
    const nsp_h2 b = nsp_fp8_widen(v.x) * scale;
    const nsp_h2 c = nsp_fp8_widen(v.y << 8) * scale;
    const nsp_h2 d = nsp_fp8_widen(v.y) * scale;
    return nsp_h8{a.x, b.x, a.y, b.y, c.x, d.x, c.y, d.y};
}

// Sum of the integers of all lanes; every lane gets it.
__device__ __forceinline__ uint32_t nsp_wave_sum(uint32_t v) {
    int32_t s = sb32::sum8(static_cast<int32_t>(v));
    s += static_cast<int32_t>(swap_by8(static_cast<uint32_t>(s)));
    s += static_cast<int32_t>(swap16(static_cast<uint32_t>(s)));
    return static_cast<uint32_t>(s);
}

__device__ __forceinline__ float nsp_wave_max(float v) {
    v = fmaxf(v, swap16f(v));
    v = fmaxf(v, swap_by8f(v));
    v = fmaxf(v, swap8f<4>(v));
    v = fmaxf(v, swap8f<2>(v));
    return fmaxf(v, swap8f<1>(v));
}

__device__ __forceinline__ uint32_t nsp_umax(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

__device__ __forceinline__ uint32_t nsp_wave_max(uint32_t v) {
    v = nsp_umax(v, swap16(v));
    v = nsp_umax(v, swap_by8(v));
    v = nsp_umax(v, sb32::swap8<4>(v));
    v = nsp_umax(v, sb32::swap8<2>(v));
    return nsp_umax(v, sb32::swap8<1>(v));
}

// Last lane of the lower half of this lane's 2 * kHalf group.
template <int kHalf>
__device__ __forceinline__ uint32_t nsp_lower_half_end(uint32_t v) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if constexpr (kHalf == 1) {
        return sb32::move_dpp8<066442200>(v);
    } else if constexpr (kHalf == 2) {
        return sb32::move_dpp8<055551111>(v);
    } else if constexpr (kHalf == 4) {
        return sb32::move_dpp8<033333333>(v);
    } else if constexpr (kHalf == 8) {
        return __builtin_amdgcn_permlane16(v, v, 0x77777777u, 0x77777777u, true, false);
    } else {
        return __builtin_amdgcn_permlanex16(v, v, 0xFFFFFFFFu, 0xFFFFFFFFu, true, false);
    }
#else
    const int32_t lane = threadIdx.x & 31;
    return __shfl(v, (lane & ~(2 * kHalf - 1)) + kHalf - 1);
#endif
}

template <int kHalf>
__device__ __forceinline__ uint32_t nsp_scan_step(uint32_t x) {
    const uint32_t end = nsp_lower_half_end<kHalf>(x);
    return x + ((threadIdx.x & kHalf) ? end : 0u);
}

// Sum over the lanes below this one.  `total` is the sum of all lanes.
__device__ __forceinline__ uint32_t nsp_wave_scan(uint32_t v, uint32_t& total) {
    uint32_t x = nsp_scan_step<1>(v);
    x = nsp_scan_step<2>(x);
    x = nsp_scan_step<4>(x);
    x = nsp_scan_step<8>(x);
    x = nsp_scan_step<16>(x);
#if defined(__gfx1200__) || defined(__gfx1201__)
    total = __builtin_amdgcn_readlane(x, 31);
#else
    total = __shfl(x, 31);
#endif
    return x - v;
}

__device__ __forceinline__ float nsp_wave_sum(float v) {
    return nano_wave::sum_wave_16_to_1(v);
}

__device__ __forceinline__ double nsp_wave_sum(double v) {
    return nano_wave::sum_wave_f64(v);
}

// Block-wide reduction of 256 per-thread values in the pairing order of the
// halving loop (128, 64, 32, 16, ... 1).  Each wave folds one 8-value column
// per lane, so one barrier replaces the nine of the loop.
template <typename T>
__device__ __forceinline__ T nsp_tree_sum_256(const T* values) {
    const int32_t lane = threadIdx.x & 31;
    T x[8];
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
        x[w] = values[lane + 32 * w];
    }
    const T even = (x[0] + x[4]) + (x[2] + x[6]);
    const T odd = (x[1] + x[5]) + (x[3] + x[7]);
    return nsp_wave_sum(even + odd);
}

// ---------------------------------------------------------------------------
// LayerNorm for the indexer query (3072 wide) and key (128 wide).  The mean
// and variance sums use f64 and are cast to f32, matching the CPU reference's
// f64 accumulation and f32 mean/variance.  `out` or `out_q8` may be null.
// ---------------------------------------------------------------------------
constexpr int32_t kNormBlock = 256;
constexpr int32_t kNormMaxPerThread = 16;

// Normalizes one row across a 256-thread block.  Thread t owns elements
// t, t + 256, ...; the row stays in registers for all three passes.
template <int32_t kPerThread>
__device__ __forceinline__ void nsp_layernorm_row(
    const float* xr,
    const float* weight,
    const float* bias,
    int32_t n,
    float eps,
    double* s_red,
    float* y
) {
    const int32_t tid = threadIdx.x;
    float x[kPerThread];
    float w[kPerThread];
    float b[kPerThread];
#pragma unroll
    for (int32_t j = 0; j < kPerThread; ++j) {
        const int32_t i = tid + j * kNormBlock;
        if (i < n) {
            x[j] = xr[i];
            w[j] = weight[i];
            b[j] = bias[i];
        }
    }
    double sum = 0.0;
#pragma unroll
    for (int32_t j = 0; j < kPerThread; ++j) {
        if (tid + j * kNormBlock < n) {
            sum += static_cast<double>(x[j]);
        }
    }
    s_red[tid] = sum;
    lds_barrier();
    const float mean =
        static_cast<float>(nsp_tree_sum_256(s_red) / static_cast<double>(n));
    // Every lane has read the sums before any lane replaces them.
    lds_barrier();

    double var_sum = 0.0;
#pragma unroll
    for (int32_t j = 0; j < kPerThread; ++j) {
        if (tid + j * kNormBlock < n) {
            const float d = x[j] - mean;
            var_sum += static_cast<double>(d * d);
        }
    }
    s_red[tid] = var_sum;
    lds_barrier();
    const float variance =
        static_cast<float>(nsp_tree_sum_256(s_red) / static_cast<double>(n));
    const float scale = 1.0f / sqrtf(variance + eps);
#pragma unroll
    for (int32_t j = 0; j < kPerThread; ++j) {
        if (tid + j * kNormBlock < n) {
            y[j] = fmaf((x[j] - mean) * scale, w[j], b[j]);
        }
    }
}

template <int32_t kPerThread>
__global__ void __launch_bounds__(256) nano_sparse_layernorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    nano_wave::Q81* __restrict__ out_q8,
    int32_t rows,
    int32_t n,
    float eps
) {
    const int32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ double s_red[kNormBlock];
    float y[kPerThread];
    nsp_layernorm_row<kPerThread>(
        x + static_cast<size_t>(row) * n, weight, bias, n, eps, s_red, y);
#pragma unroll
    for (int32_t j = 0; j < kPerThread; ++j) {
        const int32_t i = threadIdx.x + j * kNormBlock;
        if (i < n) {
            if (out != nullptr) {
                out[static_cast<size_t>(row) * n + i] = y[j];
            }
            // A wave holds 32 neighboring values: one Q8_1 block.
            if (out_q8 != nullptr) {
                nano_wave::store_q81_lanes(
                    out_q8 + static_cast<size_t>(row) * (n / 32) + (i >> 5), y[j]);
            }
        }
    }
}

// Exponent byte of a group whose largest |x| has the bits `amax`: the smallest
// power of two that keeps |x| / scale within 448.  448 is 1.75 * 2^8, so the
// exponent of `amax` goes up by one when its mantissa is above 1.75.
__device__ __forceinline__ uint32_t nsp_fp8_exponent(uint32_t amax) {
    const uint32_t e = (amax + 0x1FFFFFu) >> 23;
    // Below 2^-119 the group is stored as zeros, with any scale.
    return e < 8 ? 127u : e > 255 ? 255u : e;
}

// x / scale as E4M3, rounded to nearest, ties to even.
__device__ __forceinline__ uint8_t nsp_fp8_encode(float x, uint32_t exponent) {
    const float y = fabsf(x) * __uint_as_float((262u - exponent) << 23);
    uint32_t code;
    if (y < 0x1p-6f) {
        code = static_cast<uint32_t>(rintf(y * 512.0f));
    } else {
        const uint32_t u = __float_as_uint(y);
        code = ((u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20) - 960u;
        code = code < 0x7Eu ? code : 0x7Eu;
    }
    return static_cast<uint8_t>(((__float_as_uint(x) >> 24) & 0x80u) | code);
}

// Convert one token's K/V/indexer-key rows to the cache format and write them
// into the chunk selected by the absolute token position.  With norm weights
// the indexer key arrives raw and is normalized here, which saves a launch.
template <bool kNormKey, bool kFp8>
__global__ void __launch_bounds__(256) nano_sparse_store_kv_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ idx_k,
    const float* __restrict__ norm_w,
    const float* __restrict__ norm_b,
    const uint64_t* __restrict__ k_table,
    const uint64_t* __restrict__ v_table,
    const uint64_t* __restrict__ idx_table,
    float* __restrict__ idx_out,
    int32_t token_start,
    int32_t t,
    int32_t chunk_shift,
    float eps
) {
    static_assert(kKeyDim == 256 && kValDim == 256 && kIdxDim <= 256);
    const int32_t local_token = blockIdx.x;
    if (local_token >= t) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t pos = token_start + local_token;
    const int32_t chunk = pos >> chunk_shift;
    const int32_t off = pos & ((1 << chunk_shift) - 1);

    const float kv = k[static_cast<size_t>(local_token) * kKeyDim + tid];
    const float vv = v[static_cast<size_t>(local_token) * kValDim + tid];
    const float* idx_row = idx_k + static_cast<size_t>(local_token) * kIdxDim;
    float iv = 0.0f;
    if constexpr (kNormKey) {
        __shared__ double s_red[kNormBlock];
        float y[1];
        nsp_layernorm_row<1>(idx_row, norm_w, norm_b, kIdxDim, eps, s_red, y);
        if (tid < kIdxDim) {
            iv = y[0];
            if (idx_out != nullptr) {
                idx_out[static_cast<size_t>(local_token) * kIdxDim + tid] = iv;
            }
        }
    } else if (tid < kIdxDim) {
        iv = idx_row[tid];
    }

    if constexpr (kFp8) {
        // Threads 0 .. 127 own the first group of K and V and the indexer key,
        // the others the second group of K and V.
        static_assert(kGroup == 128 && kIdxDim == kGroup);
        const float x[3] = {kv, vv, iv};
        const uint64_t rows[3] = {k_table[chunk], v_table[chunk], idx_table[chunk]};
        const int32_t group = tid >> 7;
        __shared__ uint32_t s_amax[3][8];
        // Compared as integers, a NaN is above every number.
#pragma unroll
        for (int32_t r = 0; r < 3; ++r) {
            const uint32_t m = nsp_wave_max(__float_as_uint(fabsf(x[r])));
            if ((tid & 31) == 0) {
                s_amax[r][tid >> 5] = m;
            }
        }
        lds_barrier();
#pragma unroll
        for (int32_t r = 0; r < 3; ++r) {
            if (r == 2 && group > 0) {
                break;
            }
            const uint32_t* m = &s_amax[r][group * 4];
            const uint32_t e = nsp_fp8_exponent(
                nsp_umax(nsp_umax(m[0], m[1]), nsp_umax(m[2], m[3])));
            const int32_t dim = r == 2 ? kIdxDim : kKeyDim;
            uint8_t* dst = reinterpret_cast<uint8_t*>(rows[r]);
            dst[static_cast<size_t>(off) * dim + tid] = nsp_fp8_encode(x[r], e);
            if ((tid & 127) == 0) {
                const uint64_t to =
                    r == 2 ? KvRows<true, kIdxDim>::exponents(rows[r], off, chunk_shift)
                           : KvRows<true, kKeyDim>::exponents(rows[r], off, chunk_shift);
                reinterpret_cast<uint8_t*>(to)[group] = static_cast<uint8_t>(e);
            }
        }
    } else {
        __half* k_dst = reinterpret_cast<__half*>(k_table[chunk]) +
                        static_cast<size_t>(off) * kKeyDim;
        __half* v_dst = reinterpret_cast<__half*>(v_table[chunk]) +
                        static_cast<size_t>(off) * kValDim;
        __half* idx_dst = reinterpret_cast<__half*>(idx_table[chunk]) +
                          static_cast<size_t>(off) * kIdxDim;
        k_dst[tid] = __float2half_rn(kv);
        v_dst[tid] = __float2half_rn(vv);
        if (tid < kIdxDim) {
            idx_dst[tid] = __float2half_rn(iv);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact top-k for one query per block, written in ascending cell order.
//
// Keys order by score first and by lower token index on ties.  Only the 32
// score bits need radix passes: three histogram passes find the k-th score
// and how many of the cells that tie with it belong to the result, and since
// cells are emitted in index order, those are simply the first ones.  A count
// pass gives every 512-cell run its output position, so no sort is needed.
// ---------------------------------------------------------------------------
constexpr int32_t kTopKBlock = 1024;
constexpr int32_t kTopKWaves = kTopKBlock / 32;
constexpr int32_t kRun = 512;             // cells one wave scans per step
constexpr int32_t kHistWords = 8192;
constexpr int32_t kMaxRuns = 1024;        // at most 524,288 cells

// Monotonic unsigned image of a float: larger value, larger integer.
__device__ __forceinline__ uint32_t nsp_order(uint32_t bits) {
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) |
                   0x80000000u);
}

// Loads 512 consecutive scores for one wave.  Lane l gets four groups of four
// cells; group j starts at base + 128 * j + 4 * l, so each instruction reads
// one contiguous 512-byte range.  Cells past the end get the lowest key.
__device__ __forceinline__ void nsp_load_run(
    const float* row,
    int32_t base,
    int32_t n,
    uint32_t (&o)[16]
) {
    const int32_t lane = threadIdx.x & 31;
    if (base + kRun <= n) {
        const uint64_t addr = nsp_addr(row + base) + lane * 16;
        nsp_u4 g[4];
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            g[j] = nsp_load<nsp_u4>(addr + j * 512);
        }
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
#pragma unroll
            for (int32_t e = 0; e < 4; ++e) {
                o[4 * j + e] = nsp_order(g[j][e]);
            }
        }
    } else {
        // Clamped addresses instead of branches: all 16 loads stay in flight.
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            const int32_t cell = base + 128 * (i >> 2) + 4 * lane + (i & 3);
            o[i] = __float_as_uint(row[cell < n ? cell : n - 1]);
        }
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            const int32_t cell = base + 128 * (i >> 2) + 4 * lane + (i & 3);
            o[i] = cell < n ? nsp_order(o[i]) : 0u;
        }
    }
}

// Exclusive prefix sum of one value per thread over the whole block.
// Contains one barrier; `s_tot` holds one word per wave.
__device__ __forceinline__ uint32_t nsp_block_scan(uint32_t v, uint32_t* s_tot) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t wave = threadIdx.x >> 5;
    uint32_t total;
    const uint32_t below = nsp_wave_scan(v, total);
    if (lane == 0) {
        s_tot[wave] = total;
    }
    lds_barrier();
    return below + nsp_wave_sum(lane < wave ? s_tot[lane] : 0u);
}

// One histogram pass over the kBits bits at kShift of every key whose higher
// bits equal `prefix`.  Lanes spread over kCopies counters per bin so that
// equal digits inside a wave rarely meet at the same LDS bank.  On return
// `prefix` has the digit of the k-th key appended and `remaining` is its rank
// among the keys that share the new prefix.
template <int32_t kShift, int32_t kBits, int32_t kCopies>
__device__ __forceinline__ void nsp_radix_pass(
    const float* row,
    int32_t n,
    uint32_t* s_hist,
    uint32_t* s_tot,
    uint32_t* s_ctl,
    uint32_t& prefix,
    uint32_t& remaining
) {
    constexpr int32_t kBins = 1 << kBits;
    static_assert(kBins * kCopies <= kHistWords);
    const int32_t tid = threadIdx.x;
    const uint32_t copy = tid & (kCopies - 1);

    for (int32_t base = (tid >> 5) * kRun; base < n; base += kTopKWaves * kRun) {
        uint32_t o[16];
        nsp_load_run(row, base, n, o);
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            bool take = true;
            if constexpr (kShift + kBits < 32) {
                take = (o[i] >> (kShift + kBits)) == prefix;
            }
            if (take) {
                const uint32_t bin = (o[i] >> kShift) & (kBins - 1);
                atomicAdd(&s_hist[bin * kCopies + copy], 1u);
            }
        }
    }
    lds_barrier();

    // Thread order is descending bin order.
    constexpr int32_t kPer = kBins > kTopKBlock ? kBins / kTopKBlock : 1;
    uint32_t count[kPer];
    uint32_t sum = 0;
#pragma unroll
    for (int32_t i = 0; i < kPer; ++i) {
        count[i] = 0;
        const int32_t bin = kBins - 1 - (tid * kPer + i);
        if (bin >= 0) {
#pragma unroll
            for (int32_t c = 0; c < kCopies; ++c) {
                count[i] += s_hist[bin * kCopies + c];
            }
#pragma unroll
            for (int32_t c = 0; c < kCopies; ++c) {
                s_hist[bin * kCopies + c] = 0;
            }
        }
        sum += count[i];
    }
    uint32_t above = nsp_block_scan(sum, s_tot);
#pragma unroll
    for (int32_t i = 0; i < kPer; ++i) {
        if (above < remaining && remaining <= above + count[i]) {
            s_ctl[0] = static_cast<uint32_t>(kBins - 1 - (tid * kPer + i));
            s_ctl[1] = remaining - above;
        }
        above += count[i];
    }
    lds_barrier();
    prefix = (prefix << kBits) | s_ctl[0];
    remaining = s_ctl[1];
    // The next pass writes s_ctl only after two more barriers.
}

__global__ void __launch_bounds__(1024) nano_sparse_topk_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ n_allowed,
    int32_t fixed_n,
    uint32_t* __restrict__ out,
    int32_t queries,
    int32_t score_stride,
    int32_t k
) {
    const int32_t q = blockIdx.x;
    if (q >= queries) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t n = (n_allowed != nullptr) ? n_allowed[q] : fixed_n;
    const float* row = scores + static_cast<size_t>(q) * score_stride;
    uint32_t* dst = out + static_cast<size_t>(q) * k;
    if (n <= k) {
        for (int32_t i = tid; i < n; i += kTopKBlock) {
            dst[i] = static_cast<uint32_t>(i);
        }
        return;
    }

    __shared__ uint32_t s_hist[kHistWords];
    __shared__ uint32_t s_tot[2 * kTopKWaves];
    __shared__ uint32_t s_ctl[2];
#pragma unroll
    for (int32_t i = 0; i < kHistWords / kTopKBlock; ++i) {
        s_hist[tid + i * kTopKBlock] = 0;
    }
    lds_barrier();

    uint32_t threshold = 0;
    uint32_t ties = static_cast<uint32_t>(k);
    nsp_radix_pass<23, 9, 16>(row, n, s_hist, s_tot, s_ctl, threshold, ties);
    nsp_radix_pass<12, 11, 4>(row, n, s_hist, s_tot, s_ctl, threshold, ties);
    nsp_radix_pass<0, 12, 2>(row, n, s_hist, s_tot, s_ctl, threshold, ties);

    // Cells above and at the threshold, per 512-cell run.
    uint32_t* s_above = s_hist;
    uint32_t* s_equal = s_hist + kMaxRuns;
    uint32_t* s_any = s_hist + 2 * kMaxRuns;
    for (int32_t base = (tid >> 5) * kRun; base < n; base += kTopKWaves * kRun) {
        uint32_t o[16];
        nsp_load_run(row, base, n, o);
        uint32_t counts = 0;
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            counts += o[i] > threshold ? 1u : 0u;
            counts += o[i] == threshold ? 0x10000u : 0u;
        }
        counts = nsp_wave_sum(counts);
        if (lane == 0) {
            const int32_t run = base / kRun;
            s_above[run] = counts & 0xFFFFu;
            s_equal[run] = counts >> 16;
            s_any[run] = counts;
        }
    }
    lds_barrier();
    {
        // Runs past the end keep their zeros from the histogram passes.
        const uint32_t above = s_above[tid];
        const uint32_t equal = s_equal[tid];
        const uint32_t above_before = nsp_block_scan(above, s_tot);
        const uint32_t equal_before = nsp_block_scan(equal, s_tot + kTopKWaves);
        lds_barrier();
        s_above[tid] = above_before;
        s_equal[tid] = equal_before;
    }
    lds_barrier();

    for (int32_t base = (tid >> 5) * kRun; base < n; base += kTopKWaves * kRun) {
        const int32_t run = base / kRun;
        const uint32_t any = s_any[run];
        const uint32_t above_base = s_above[run];
        const uint32_t equal_base = s_equal[run];
        if ((any & 0xFFFFu) == 0 && ((any >> 16) == 0 || equal_base >= ties)) {
            continue;
        }
        uint32_t o[16];
        nsp_load_run(row, base, n, o);
        // One byte per group: a lane has at most 4 cells in a group and a
        // wave at most 128, so the packed scan cannot carry between bytes.
        uint32_t above = 0;
        uint32_t equal = 0;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
#pragma unroll
            for (int32_t e = 0; e < 4; ++e) {
                above += (o[4 * j + e] > threshold ? 1u : 0u) << (8 * j);
                equal += (o[4 * j + e] == threshold ? 1u : 0u) << (8 * j);
            }
        }
        uint32_t above_total;
        uint32_t equal_total;
        const uint32_t above_scan = nsp_wave_scan(above, above_total);
        const uint32_t equal_scan = nsp_wave_scan(equal, equal_total);
        uint32_t above_group = above_base;
        uint32_t equal_group = equal_base;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            uint32_t a = above_group + ((above_scan >> (8 * j)) & 0xFFu);
            uint32_t t = equal_group + ((equal_scan >> (8 * j)) & 0xFFu);
#pragma unroll
            for (int32_t e = 0; e < 4; ++e) {
                const uint32_t key = o[4 * j + e];
                const bool is_above = key > threshold;
                const bool is_equal = key == threshold;
                if (is_above || (is_equal && t < ties)) {
                    const uint32_t pos = a + (t < ties ? t : ties);
                    dst[pos] =
                        static_cast<uint32_t>(base + 128 * j + 4 * lane + e);
                }
                a += is_above ? 1u : 0u;
                t += is_equal ? 1u : 0u;
            }
            above_group += (above_total >> (8 * j)) & 0xFFu;
            equal_group += (equal_total >> (8 * j)) & 0xFFu;
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-block exact top-k for one query.  Decode has one query, so the
// single-block kernel above uses one CU for the whole 100K scan.  This path
// processes one 512-cell run per wave across many blocks.  Each pass builds
// a per-block histogram and merges it with global atomics; a one-block
// threshold pass selects the next radix digit.  The key is split 11+11+10
// bits, which yields the same k-th key and tie count as the 9+11+12 split in
// the single-block kernel.  The final count/write pair emits the selected
// cells in ascending index order, exactly as the single-block path does.
//
// The host wrapper prepares the scratch before the first decode, outside
// graph capture, and binds it to the compute stream.  The select passes clear
// the histogram they consumed, so a call can be replayed on that stream
// without host readback or a grid-wide barrier.  The wrapper also takes the
// single-block path for more than one query, n <= k, or another stream.
// ---------------------------------------------------------------------------
constexpr int32_t kMultiBlock = 256;
constexpr int32_t kMultiCopies = 4;
constexpr int32_t kMultiMaxBins = 2048;
constexpr int32_t kMultiHistWords = kMultiMaxBins * kMultiCopies;
constexpr int32_t kMultiHist0Bins = 2048;
constexpr int32_t kMultiHist1Bins = 2048;
constexpr int32_t kMultiHist2Bins = 1024;
constexpr int32_t kMultiHistTotal = kMultiHist0Bins + kMultiHist1Bins + kMultiHist2Bins;
constexpr int32_t kMultiControlWords = 4;
constexpr int32_t kMultiControlOffset = kMultiHistTotal;
constexpr int32_t kMultiRunAboveOffset = kMultiControlOffset + kMultiControlWords;
constexpr int32_t kMultiRunEqualOffset = kMultiRunAboveOffset + kMaxRuns;
constexpr int32_t kMultiScratchWords = kMultiRunEqualOffset + kMaxRuns;

// One histogram pass.  Each run is loaded by one wave, so the last partial
// run contributes the same zero-padded keys as the single-block kernel.
template <int32_t kShift, int32_t kBits>
__global__ void __launch_bounds__(kMultiBlock) nano_sparse_topk_multi_hist_kernel(
    const float* __restrict__ scores,
    int32_t n,
    uint32_t* __restrict__ hist,
    const uint32_t* __restrict__ control
) {
    constexpr int32_t kBins = 1 << kBits;
    constexpr bool kFiltered = kShift + kBits < 32;
    const int32_t tid = threadIdx.x;
    const uint32_t copy = static_cast<uint32_t>(tid) & (kMultiCopies - 1);
    __shared__ uint32_t s_hist[kMultiHistWords];

    for (int32_t i = tid; i < kBins * kMultiCopies; i += kMultiBlock) {
        s_hist[i] = 0;
    }
    lds_barrier();

    const uint32_t prefix = kFiltered ? control[0] : 0u;
    const int32_t total_runs = (n + kRun - 1) / kRun;
    const int32_t global_warp = (blockIdx.x * kMultiBlock + tid) >> 5;
    const int32_t total_warps = gridDim.x * (kMultiBlock / 32);
    for (int32_t run = global_warp; run < total_runs; run += total_warps) {
        uint32_t o[16];
        nsp_load_run(scores, run * kRun, n, o);
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            const uint32_t key = o[i];
            if constexpr (kFiltered) {
                if ((key >> (kShift + kBits)) != prefix) {
                    continue;
                }
            }
            const uint32_t bin = (key >> kShift) & static_cast<uint32_t>(kBins - 1);
            atomicAdd(&s_hist[bin * kMultiCopies + copy], 1u);
        }
    }
    lds_barrier();

    for (int32_t b = tid; b < kBins; b += kMultiBlock) {
        uint32_t sum = 0;
#pragma unroll
        for (int32_t c = 0; c < kMultiCopies; ++c) {
            const int32_t at = b * kMultiCopies + c;
            sum += s_hist[at];
            s_hist[at] = 0;
        }
        if (sum != 0) {
            atomicAdd(&hist[b], sum);
        }
    }
}

// Select the next radix digit in one block.  Stage 0 starts from `remaining =
// k`; later stages read the running prefix/rank from control[0..1].  Stage 2
// publishes the full threshold and the number of tied cells in control[2..3].
template <int32_t kBins, int32_t kShift, int32_t kStage>
__global__ void __launch_bounds__(kMultiBlock) nano_sparse_topk_multi_select_kernel(
    uint32_t* __restrict__ hist,
    uint32_t* __restrict__ control,
    uint32_t first_remaining
) {
    constexpr int32_t kPer = kBins / kMultiBlock;
    static_assert(kBins % kMultiBlock == 0 && kPer <= 8);
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    __shared__ uint32_t s_scan[32];
    __shared__ uint32_t s_pick[2];

    const uint32_t prefix = (kStage == 0) ? 0u : control[0];
    uint32_t remaining = (kStage == 0) ? first_remaining : control[1];
    uint32_t count[kPer];
    uint32_t sum = 0;
    const int32_t first = kBins - 1 - tid * kPer;
#pragma unroll
    for (int32_t i = 0; i < kPer; ++i) {
        count[i] = hist[first - i];
        sum += count[i];
    }
    uint32_t wave_total;
    uint32_t below = nsp_wave_scan(sum, wave_total);
    if (lane == 0) {
        s_scan[tid >> 5] = wave_total;
    }
    lds_barrier();
    const uint32_t above = below + nsp_wave_sum(lane < (tid >> 5) ? s_scan[lane] : 0u);
    if (above < remaining && remaining <= above + sum) {
        uint32_t base = above;
#pragma unroll
        for (int32_t i = 0; i < kPer; ++i) {
            if (remaining > base && remaining <= base + count[i]) {
                s_pick[0] = static_cast<uint32_t>(first - i);
                s_pick[1] = remaining - base;
            }
            base += count[i];
        }
    }
    lds_barrier();

    const uint32_t digit = s_pick[0];
    remaining = s_pick[1];
    if (tid == 0) {
        if constexpr (kStage == 0) {
            control[0] = digit;
            control[1] = remaining;
        } else if constexpr (kStage == 1) {
            control[0] = (prefix << kShift) | digit;
            control[1] = remaining;
        } else {
            control[2] = (prefix << kShift) | digit;
            control[3] = remaining;
        }
    }
    for (int32_t b = tid; b < kBins; b += kMultiBlock) {
        hist[b] = 0;
    }
}

// Count keys above and equal to the threshold for each 512-cell run.
__global__ void __launch_bounds__(kMultiBlock) nano_sparse_topk_multi_count_kernel(
    const float* __restrict__ scores,
    int32_t n,
    const uint32_t* __restrict__ control,
    uint32_t* __restrict__ run_above,
    uint32_t* __restrict__ run_equal
) {
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const uint32_t threshold = control[2];
    const int32_t total_runs = (n + kRun - 1) / kRun;
    const int32_t global_warp = (blockIdx.x * kMultiBlock + tid) >> 5;
    const int32_t total_warps = gridDim.x * (kMultiBlock / 32);
    for (int32_t run = global_warp; run < total_runs; run += total_warps) {
        uint32_t o[16];
        nsp_load_run(scores, run * kRun, n, o);
        uint32_t counts = 0;
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            counts += o[i] > threshold ? 1u : 0u;
            counts += o[i] == threshold ? 0x10000u : 0u;
        }
        counts = nsp_wave_sum(counts);
        if (lane == 0) {
            run_above[run] = counts & 0xFFFFu;
            run_equal[run] = counts >> 16;
        }
    }
}

// Emit the selected cells in ascending index order.  Each wave first sums the
// counts of all earlier runs, so no inter-block prefix kernel is needed.
__global__ void __launch_bounds__(kMultiBlock) nano_sparse_topk_multi_write_kernel(
    const float* __restrict__ scores,
    uint32_t* __restrict__ out,
    int32_t n,
    const uint32_t* __restrict__ control,
    const uint32_t* __restrict__ run_above,
    const uint32_t* __restrict__ run_equal
) {
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const uint32_t threshold = control[2];
    const uint32_t ties = control[3];
    const int32_t total_runs = (n + kRun - 1) / kRun;
    const int32_t global_warp = (blockIdx.x * kMultiBlock + tid) >> 5;
    const int32_t total_warps = gridDim.x * (kMultiBlock / 32);
    for (int32_t run = global_warp; run < total_runs; run += total_warps) {
        uint32_t above_base = 0;
        uint32_t equal_base = 0;
        for (int32_t r = lane; r < run; r += 32) {
            above_base += run_above[r];
            equal_base += run_equal[r];
        }
        above_base = nsp_wave_sum(above_base);
        equal_base = nsp_wave_sum(equal_base);
        if (run_above[run] == 0 && (run_equal[run] == 0 || equal_base >= ties)) {
            continue;
        }

        uint32_t o[16];
        const int32_t base = run * kRun;
        nsp_load_run(scores, base, n, o);
        uint32_t above = 0;
        uint32_t equal = 0;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
#pragma unroll
            for (int32_t e = 0; e < 4; ++e) {
                above += (o[4 * j + e] > threshold ? 1u : 0u) << (8 * j);
                equal += (o[4 * j + e] == threshold ? 1u : 0u) << (8 * j);
            }
        }
        uint32_t above_total;
        uint32_t equal_total;
        const uint32_t above_scan = nsp_wave_scan(above, above_total);
        const uint32_t equal_scan = nsp_wave_scan(equal, equal_total);
        uint32_t above_group = above_base;
        uint32_t equal_group = equal_base;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            uint32_t a = above_group + ((above_scan >> (8 * j)) & 0xFFu);
            uint32_t t = equal_group + ((equal_scan >> (8 * j)) & 0xFFu);
#pragma unroll
            for (int32_t e = 0; e < 4; ++e) {
                const uint32_t key = o[4 * j + e];
                const bool is_above = key > threshold;
                const bool is_equal = key == threshold;
                if (is_above || (is_equal && t < ties)) {
                    const uint32_t pos = a + (t < ties ? t : ties);
                    out[pos] = static_cast<uint32_t>(base + 128 * j + 4 * lane + e);
                }
                a += is_above ? 1u : 0u;
                t += is_equal ? 1u : 0u;
            }
            above_group += (above_total >> (8 * j)) & 0xFFu;
            equal_group += (equal_total >> (8 * j)) & 0xFFu;
        }
    }
}

// ---------------------------------------------------------------------------
// Cell scores.  A quad of lanes owns one cache row; each lane holds eight
// neighboring dimensions of every 32-wide step, read as one load.
// ---------------------------------------------------------------------------

// Sum of 32 partial products in the order 16, 8, 4, 2, 1.  Lane p of a quad
// holds partials 8p .. 8p + 7, so only the first two steps cross lanes.  The
// four lanes add the same pairs and all return the same bits.
__device__ __forceinline__ float nsp_quad_sum(const float (&v)[8]) {
    float s[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        s[i] = add_xor1f(add_xor2f(v[i]));
    }
    const float a = (s[0] + s[4]) + (s[2] + s[6]);
    const float b = (s[1] + s[5]) + (s[3] + s[7]);
    return a + b;
}

// ---------------------------------------------------------------------------
// Four-head lightning indexer scores for up to 16 query tokens.  A block scans
// `rounds` * 256 keys; every wave takes 32 keys per round, and each key row is
// read once for all query tokens.
// ---------------------------------------------------------------------------
constexpr int32_t kScanBlock = 256;
constexpr int32_t kScanKeys = 256;  // keys of one round
constexpr int32_t kScanRows = 4;    // keys per quad and round

template <bool kFp8>
__global__ void __launch_bounds__(256) nano_sparse_indexer_scores_kernel(
    const float* __restrict__ q,
    const float* __restrict__ weights,
    const uint64_t* __restrict__ idx_table,
    float* __restrict__ scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_shift,
    int32_t rounds,
    float weight_scale
) {
    __shared__ float s_q[kMaxQueries * kIndexerHeads * kIdxDim];
    __shared__ float s_w[kMaxQueries * kIndexerHeads];

    const int32_t tid = threadIdx.x;
    const int32_t qn = queries * kIndexerHeads * kIdxDim;
    for (int32_t i = tid * 4; i < qn; i += kScanBlock * 4) {
        *reinterpret_cast<nsp_f4*>(s_q + i) = nsp_load<nsp_f4>(nsp_addr(q + i));
    }
    if (tid < queries * kIndexerHeads) {
        s_w[tid] = weights[tid] * weight_scale;
    }
    lds_barrier();

    const int32_t wave = tid >> 5;
    const int32_t quad = (tid & 31) >> 2;
    const int32_t part = tid & 3;
    const int32_t start = blockIdx.x * rounds * kScanKeys;

    for (int32_t r = 0; r < rounds; ++r) {
        // 32 keys, aligned to 32, so they share one chunk.
        const int32_t base = start + r * kScanKeys + wave * 32;
        if (base >= n_total) {
            break;
        }
        using Rows = KvRows<kFp8, kIdxDim>;
        const uint64_t chunk = idx_table[base >> chunk_shift];
        const uint32_t off = (base & ((1 << chunk_shift) - 1)) + quad;
        const uint64_t addr =
            chunk + static_cast<uint64_t>(off) * Rows::kBytes + part * (Rows::kBytes / 16);
        nsp_h8 key[kScanRows][4];
        if constexpr (kFp8) {
            const uint64_t exponents = Rows::exponents(chunk, off, chunk_shift);
            nsp_u2 raw[kScanRows][4];
            uint32_t e[kScanRows];
#pragma unroll
            for (int32_t u = 0; u < kScanRows; ++u) {
                e[u] = nsp_load<uint8_t>(exponents + u * 8);
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    raw[u][j] = nsp_load<nsp_u2>(addr + u * 8 * kIdxDim + j * 32);
                }
            }
#pragma unroll
            for (int32_t u = 0; u < kScanRows; ++u) {
                const float scale = nsp_fp8_scale(e[u]);
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    key[u][j] = nsp_fp8_decode(raw[u][j], scale);
                }
            }
        } else {
#pragma unroll
            for (int32_t u = 0; u < kScanRows; ++u) {
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    key[u][j] = nsp_load<nsp_h8>(addr + u * 8 * (kIdxDim * 2) + j * 64);
                }
            }
        }

        for (int32_t qi = 0; qi < queries; ++qi) {
            float score[kScanRows] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma nounroll
            for (int32_t h = 0; h < kIndexerHeads; ++h) {
                const float* qh = s_q + (qi * kIndexerHeads + h) * kIdxDim + part * 8;
                nsp_f4 qv[4][2];
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    qv[j][0] = *reinterpret_cast<const nsp_f4*>(qh + 32 * j);
                    qv[j][1] = *reinterpret_cast<const nsp_f4*>(qh + 32 * j + 4);
                }
                const float w = s_w[qi * kIndexerHeads + h];
#pragma unroll
                for (int32_t u = 0; u < kScanRows; ++u) {
                    float p[8];
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        const int32_t v = i >> 2;
                        const int32_t e = i & 3;
                        float s = qv[1][v][e] * static_cast<float>(key[u][1][i]);
                        s = fmaf(qv[0][v][e], static_cast<float>(key[u][0][i]), s);
                        s = fmaf(qv[2][v][e], static_cast<float>(key[u][2][i]), s);
                        p[i] = fmaf(qv[3][v][e], static_cast<float>(key[u][3][i]), s);
                    }
                    score[u] = fmaf(fmaxf(nsp_quad_sum(p), 0.0f), w, score[u]);
                }
            }
            // Lane p of a quad writes the quad's p-th key.
            const int32_t cell = base + part * 8 + quad;
            const float mine = part == 0 ? score[0]
                             : part == 1 ? score[1]
                             : part == 2 ? score[2] : score[3];
            if (cell < n_total) {
                scores[static_cast<size_t>(qi) * score_stride + cell] = mine;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Candidate reuse (SWIK_IDX_REUSE): one decode query scores only a list of
// cells.  Candidate j is `list[j]` for j < m and cell `first_new + j - m`
// after it, so the cells written since the last full scan need no list
// entries.  Each cell's score is computed exactly as in
// nano_sparse_indexer_scores_kernel, so a candidate gets the same bits as in a
// full scan; only the set of scored cells differs.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t nsp_candidate(
    const uint32_t* __restrict__ list, int32_t m, int32_t first_new, int32_t j
) {
    return j < m ? list[j] : static_cast<uint32_t>(first_new + (j - m));
}

template <bool kFp8>
__global__ void __launch_bounds__(256) nano_sparse_indexer_scores_list_kernel(
    const float* __restrict__ q,
    const float* __restrict__ weights,
    const uint64_t* __restrict__ idx_table,
    const uint32_t* __restrict__ list,
    int32_t m,
    int32_t first_new,
    int32_t n_cand,
    float* __restrict__ scores,
    int32_t chunk_shift,
    int32_t rounds,
    float weight_scale
) {
    __shared__ float s_q[kIndexerHeads * kIdxDim];
    __shared__ float s_w[kIndexerHeads];

    const int32_t tid = threadIdx.x;
    for (int32_t i = tid * 4; i < kIndexerHeads * kIdxDim; i += kScanBlock * 4) {
        *reinterpret_cast<nsp_f4*>(s_q + i) = nsp_load<nsp_f4>(nsp_addr(q + i));
    }
    if (tid < kIndexerHeads) {
        s_w[tid] = weights[tid] * weight_scale;
    }
    lds_barrier();

    using Rows = KvRows<kFp8, kIdxDim>;
    const int32_t wave = tid >> 5;
    const int32_t quad = (tid & 31) >> 2;
    const int32_t part = tid & 3;
    const int32_t start = blockIdx.x * rounds * kScanKeys;
    const uint32_t mask = (1u << chunk_shift) - 1u;

    for (int32_t r = 0; r < rounds; ++r) {
        const int32_t base = start + r * kScanKeys + wave * 32;
        if (base >= n_cand) {
            break;
        }
        nsp_h8 key[kScanRows][4];
#pragma unroll
        for (int32_t u = 0; u < kScanRows; ++u) {
            const int32_t j = min(base + quad + 8 * u, n_cand - 1);
            const uint32_t cell = nsp_candidate(list, m, first_new, j);
            const uint64_t chunk = idx_table[cell >> chunk_shift];
            const uint32_t off = cell & mask;
            const uint64_t addr = chunk + static_cast<uint64_t>(off) * Rows::kBytes + part * (Rows::kBytes / 16);
            if constexpr (kFp8) {
                const float scale = nsp_fp8_scale(nsp_load<uint8_t>(Rows::exponents(chunk, off, chunk_shift)));
#pragma unroll
                for (int32_t jj = 0; jj < 4; ++jj) {
                    key[u][jj] = nsp_fp8_decode(nsp_load<nsp_u2>(addr + jj * 32), scale);
                }
            } else {
#pragma unroll
                for (int32_t jj = 0; jj < 4; ++jj) {
                    key[u][jj] = nsp_load<nsp_h8>(addr + jj * 64);
                }
            }
        }

        float score[kScanRows] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma nounroll
        for (int32_t h = 0; h < kIndexerHeads; ++h) {
            const float* qh = s_q + h * kIdxDim + part * 8;
            nsp_f4 qv[4][2];
#pragma unroll
            for (int32_t jj = 0; jj < 4; ++jj) {
                qv[jj][0] = *reinterpret_cast<const nsp_f4*>(qh + 32 * jj);
                qv[jj][1] = *reinterpret_cast<const nsp_f4*>(qh + 32 * jj + 4);
            }
            const float w = s_w[h];
#pragma unroll
            for (int32_t u = 0; u < kScanRows; ++u) {
                float p[8];
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t v = i >> 2;
                    const int32_t e = i & 3;
                    float s = qv[1][v][e] * static_cast<float>(key[u][1][i]);
                    s = fmaf(qv[0][v][e], static_cast<float>(key[u][0][i]), s);
                    s = fmaf(qv[2][v][e], static_cast<float>(key[u][2][i]), s);
                    p[i] = fmaf(qv[3][v][e], static_cast<float>(key[u][3][i]), s);
                }
                score[u] = fmaf(fmaxf(nsp_quad_sum(p), 0.0f), w, score[u]);
            }
        }
        // Lane p of a quad writes the quad's p-th candidate.
        const int32_t j = base + part * 8 + quad;
        const float mine = part == 0 ? score[0]
                         : part == 1 ? score[1]
                         : part == 2 ? score[2] : score[3];
        if (j < n_cand) {
            scores[j] = mine;
        }
    }
}

// Turn the candidate positions chosen by a top-k into cells, in place.
__global__ void __launch_bounds__(256) nano_sparse_candidates_to_cells_kernel(
    uint32_t* __restrict__ selected,
    const uint32_t* __restrict__ list,
    int32_t m,
    int32_t first_new,
    int32_t k
) {
    const int32_t i = blockIdx.x * 256 + threadIdx.x;
    if (i < k) {
        selected[i] = nsp_candidate(list, m, first_new, static_cast<int32_t>(selected[i]));
    }
}

// Diagnostic: add to *count the cells of `a` that are also in `b`.  Both hold
// k ascending cells.
__global__ void __launch_bounds__(256) nano_sparse_count_common_kernel(
    const uint32_t* __restrict__ a,
    const uint32_t* __restrict__ b,
    int32_t k,
    uint32_t* __restrict__ count
) {
    const int32_t i = blockIdx.x * 256 + threadIdx.x;
    if (i >= k) {
        return;
    }
    const uint32_t x = a[i];
    int32_t lo = 0, hi = k;
    while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (b[mid] < x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < k && b[lo] == x) {
        atomicAdd(count, 1u);
    }
}

__global__ void __launch_bounds__(32) nano_sparse_zero_counts_kernel(
    uint32_t* __restrict__ counts,
    int32_t n
) {
    const int32_t i = blockIdx.x * 32 + threadIdx.x;
    if (i < n) {
        counts[i] = 0;
    }
}

// Fill the first n_allowed cells for dense queries (n <= k).  Rows for
// top-k queries are left untouched.
__global__ void __launch_bounds__(256) nano_sparse_fill_indices_kernel(
    const int32_t* __restrict__ n_allowed,
    int32_t fixed_n,
    uint32_t* __restrict__ out,
    int32_t queries,
    int32_t stride,
    int32_t k
) {
    const int32_t q = blockIdx.x;
    if (q >= queries) {
        return;
    }
    const int32_t n = (n_allowed != nullptr) ? n_allowed[q] : fixed_n;
    if (n > k) {
        return;
    }
    uint32_t* dst = out + static_cast<size_t>(q) * stride;
    for (int32_t i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = static_cast<uint32_t>(i);
    }
}

// ---------------------------------------------------------------------------
// Causal attention over selected cache cells.  One block owns kHeads heads of
// one query, which share every K and V row it reads.
//
//   1. Row addresses of all cells go to shared memory: two memory round trips
//      in total, instead of two per cell.
//   2. 16 waves score 16 cells each at a time (4 KiB in flight per wave).
//   3. One softmax pass: two barriers, against 21 of the halving loops.
//   4. Four waves add up V.  The sum runs over cells in ascending order for
//      every dimension, so only the loads can be parallel: the next 48 rows
//      are requested before the current 48 are added (a wave can have at most
//      63 loads outstanding).
//
// Null `indices` means cells 0 .. n - 1 (context not above the top-k).
//
// FP8 rows need their exponent bytes too.  A row has two of them, and they
// travel in the top 16 bits of its address, which are zero for GPU memory.
// ---------------------------------------------------------------------------
constexpr int32_t kAttnBlock = 512;
constexpr int32_t kAttnWaves = kAttnBlock / 32;
constexpr int32_t kScoreCells = 256;  // cells scored per block round
constexpr int32_t kValueBatch = 48;
constexpr int32_t kValueWaves = 4;
constexpr int32_t kCellSlots =
    (kTopK + kValueBatch - 1) / kValueBatch * kValueBatch;

constexpr int32_t kLineBytes = 128;
constexpr int32_t kTouches = 4;  // enough for eight blocks and kTopK cells

// Uses `v` without an instruction, so its register stays reserved until here.
__device__ __forceinline__ void nsp_keep(uint32_t v) {
#if defined(SB32_GFX12_ASM)
    asm volatile("" : : "v"(v));
#else
    (void) v;
#endif
}

constexpr uint64_t kAddressMask = (1ull << 48) - 1;

// Requests kValueBatch V rows; each lane takes two neighboring dimensions.
template <bool kFp8>
__device__ __forceinline__ void nsp_load_values(
    const uint64_t* s_addr,
    int32_t batch,
    int32_t byte_offset,
    uint32_t (&v)[kValueBatch]
) {
#pragma unroll
    for (int32_t i = 0; i < kValueBatch; ++i) {
        const uint64_t row = s_addr[batch * kValueBatch + i];
        if constexpr (kFp8) {
            v[i] = nsp_load<uint16_t>((row & kAddressMask) + byte_offset);
        } else {
            v[i] = nsp_load<uint32_t>(row + byte_offset);
        }
    }
}

// Adds kCells cells from cell `first` on.  `group` is the scale group of the
// lane's two dimensions.  An FP8 scale goes to p instead of both values: a power
// of two gives the same product either way.
template <int32_t kHeads, bool kFp8, int32_t kCells>
__device__ __forceinline__ void nsp_add_values(
    const float (*s_p)[kCellSlots],
    const uint64_t* s_addr,
    int32_t group,
    int32_t first,
    int32_t n,
    bool full,
    const uint32_t* v,
    float (&acc)[kHeads][2]
) {
    nsp_h2 value[kCells];
    float scale[kCells];
#pragma unroll
    for (int32_t i = 0; i < kCells; ++i) {
        if constexpr (kFp8) {
            // The exponents are bytes 2 and 3 of the upper address word.  The
            // rotation moves this group's byte to the exponent field.
            const uint32_t e = reinterpret_cast<const uint32_t*>(s_addr + first + i)[1];
            const uint32_t turn = group == 0 ? 25 : 1;
            scale[i] = __uint_as_float(
                ((e >> turn) | (e << (32 - turn))) & 0x7F800000u);
            // Bytes 0 and 1 go to bytes 1 and 3.
            value[i] = nsp_fp8_widen(__builtin_amdgcn_perm(0u, v[i], 0x010C000Cu));
        } else {
            value[i] = __builtin_bit_cast(nsp_h2, v[i]);
        }
    }
#pragma unroll
    for (int32_t h = 0; h < kHeads; ++h) {
        nsp_f4 p[kCells / 4];
#pragma unroll
        for (int32_t i = 0; i < kCells / 4; ++i) {
            p[i] = *reinterpret_cast<const nsp_f4*>(&s_p[h][first + 4 * i]);
            if constexpr (kFp8) {
                p[i] *= nsp_f4{scale[4 * i], scale[4 * i + 1], scale[4 * i + 2],
                               scale[4 * i + 3]};
            }
        }
        float a = acc[h][0];
        float b = acc[h][1];
        if (full) {
#pragma unroll
            for (int32_t i = 0; i < kCells; ++i) {
                a = fmaf(p[i >> 2][i & 3], static_cast<float>(value[i][0]), a);
                b = fmaf(p[i >> 2][i & 3], static_cast<float>(value[i][1]), b);
            }
        } else {
#pragma unroll
            for (int32_t i = 0; i < kCells; ++i) {
                const bool valid = first + i < n;
                a = valid ? fmaf(p[i >> 2][i & 3], static_cast<float>(value[i][0]), a) : a;
                b = valid ? fmaf(p[i >> 2][i & 3], static_cast<float>(value[i][1]), b) : b;
            }
        }
        acc[h][0] = a;
        acc[h][1] = b;
    }
}

template <int32_t kHeads, bool kFp8>
__device__ __forceinline__ void nsp_add_batch(
    const float (*s_p)[kCellSlots],
    const uint64_t* s_addr,
    int32_t group,
    int32_t batch,
    int32_t n,
    const uint32_t (&v)[kValueBatch],
    float (&acc)[kHeads][2]
) {
    // Decoded FP8 values and their scales need registers of their own.
    constexpr int32_t kCells = kFp8 ? 16 : kValueBatch;
    const int32_t first = batch * kValueBatch;
    const bool full = first + kValueBatch <= n;
#pragma unroll
    for (int32_t c = 0; c < kValueBatch; c += kCells) {
        nsp_add_values<kHeads, kFp8, kCells>(
            s_p, s_addr, group, first + c, n, full, v + c, acc);
    }
}

template <int32_t kHeads, bool kFp8>
__global__ void __launch_bounds__(512) nano_sparse_attention_kernel(
    const float* __restrict__ q,
    const uint32_t* __restrict__ indices,
    const int32_t* __restrict__ n_selected,
    int32_t fixed_n_selected,
    const uint64_t* __restrict__ k_table,
    const uint64_t* __restrict__ v_table,
    float* __restrict__ out,
    int32_t n_head,
    int32_t index_stride,
    int32_t chunk_shift,
    float scale
) {
    static_assert(kKeyDim == kValDim);
    using Rows = KvRows<kFp8, kKeyDim>;
    const int32_t qid = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t wave = tid >> 5;
    const int32_t n =
        (n_selected != nullptr) ? n_selected[qid] : fixed_n_selected;
    if (n <= 0 || n > kTopK) {
        return;
    }

    __shared__ uint64_t s_k[kTopK];
    __shared__ uint64_t s_v[kCellSlots];
    __shared__ float s_p[kHeads][kCellSlots];
    __shared__ float s_q[kHeads][kKeyDim];
    __shared__ float s_red[kHeads][256];
    __shared__ float s_max[kHeads][kAttnWaves];

    const size_t q_base =
        (static_cast<size_t>(qid) * n_head + blockIdx.x * kHeads) * kKeyDim;

    // Row addresses.  Slots past the last cell point at cell 0, so batches of
    // a fixed size never follow a bad address.
    {
        constexpr int32_t kSteps = (kCellSlots + kAttnBlock - 1) / kAttnBlock;
        const int32_t slots = n + kScoreCells < kCellSlots ? n + kScoreCells : kCellSlots;
        // No branches around the loads: a join would make the compiler wait.
        uint32_t cell[kSteps];
#pragma unroll
        for (int32_t i = 0; i < kSteps; ++i) {
            const int32_t s = tid + i * kAttnBlock;
            cell[i] = s < n ? s : 0;
        }
        if (indices != nullptr) {
            const uint64_t ids =
                nsp_addr(indices + static_cast<size_t>(qid) * index_stride);
            uint32_t id[kSteps];
#pragma unroll
            for (int32_t i = 0; i < kSteps; ++i) {
                id[i] = nsp_load<uint32_t>(ids + cell[i] * 4u);
            }
#pragma unroll
            for (int32_t i = 0; i < kSteps; ++i) {
                cell[i] = tid + i * kAttnBlock < n ? id[i] : 0;
            }
        }
#pragma unroll
        for (int32_t h = 0; h < kHeads; ++h) {
            if (tid < kKeyDim) {
                s_q[h][tid] = q[q_base + h * kKeyDim + tid];
            }
        }
        uint64_t k_row[kSteps];
        uint64_t v_row[kSteps];
        const uint32_t mask = (1u << chunk_shift) - 1u;
#pragma unroll
        for (int32_t i = 0; i < kSteps; ++i) {
            k_row[i] = k_table[cell[i] >> chunk_shift];
            v_row[i] = v_table[cell[i] >> chunk_shift];
        }
        if constexpr (kFp8) {
            uint32_t k_exp[kSteps];
            uint32_t v_exp[kSteps];
#pragma unroll
            for (int32_t i = 0; i < kSteps; ++i) {
                const uint32_t off = cell[i] & mask;
                k_exp[i] = nsp_load<uint16_t>(Rows::exponents(k_row[i], off, chunk_shift));
                v_exp[i] = nsp_load<uint16_t>(Rows::exponents(v_row[i], off, chunk_shift));
            }
#pragma unroll
            for (int32_t i = 0; i < kSteps; ++i) {
                k_row[i] |= static_cast<uint64_t>(k_exp[i]) << 48;
                v_row[i] |= static_cast<uint64_t>(v_exp[i]) << 48;
            }
        }
#pragma unroll
        for (int32_t i = 0; i < kSteps; ++i) {
            const int32_t s = tid + i * kAttnBlock;
            if (s < slots) {
                s_v[s] = v_row[i] + (cell[i] & mask) * Rows::kBytes;
                if (s < kTopK) {
                    s_k[s] = k_row[i] + (cell[i] & mask) * Rows::kBytes;
                }
            }
        }
    }
    lds_barrier();

    // All blocks of a query walk the same rows in the same order, so together
    // they would keep no more bytes in flight than one block.  First each block
    // touches its own share of the 128-byte lines: that brings K, then V, into
    // the L2 with every line requested at once.  Nothing waits for these loads
    // until the K loop is done.
    uint32_t touched[kTouches];
    {
        constexpr uint32_t kRowLines = Rows::kBytes / kLineBytes;
        const int32_t lines = n * (2 * kRowLines);
        const int32_t first = tid * gridDim.x + blockIdx.x;
        const int32_t stride = kAttnBlock * gridDim.x;
#pragma unroll
        for (int32_t i = 0; i < kTouches; ++i) {
            const int32_t line = first + i * stride;
            touched[i] = 0;
            if (line < lines) {
                const uint32_t in_table = line < lines / 2 ? line : line - lines / 2;
                const uint32_t row = in_table / kRowLines;
                uint64_t addr = line < lines / 2 ? s_k[row] : s_v[row];
                if constexpr (kFp8) {
                    addr &= kAddressMask;
                }
                touched[i] = nsp_load<uint32_t>(
                    addr + (in_table % kRowLines) * kLineBytes);
            }
        }
    }

    // q.k
    {
        const int32_t quad = lane >> 2;
        const int32_t part = lane & 3;
        float top[kHeads];
#pragma unroll
        for (int32_t h = 0; h < kHeads; ++h) {
            top[h] = -INFINITY;
        }
        for (int32_t base = wave * 16; base < n; base += kScoreCells) {
            nsp_h8 key[2][8];
            if constexpr (kFp8) {
                nsp_u2 raw[2][8];
                uint32_t e[2];
#pragma unroll
                for (int32_t u = 0; u < 2; ++u) {
                    const uint64_t row = s_k[base + quad + 8 * u];
                    e[u] = static_cast<uint32_t>(row >> 48);
#pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        raw[u][j] = nsp_load<nsp_u2>(
                            (row & kAddressMask) + part * 8 + j * 32);
                    }
                }
#pragma unroll
                for (int32_t u = 0; u < 2; ++u) {
                    const float scale[2] = {
                        nsp_fp8_scale(e[u] & 0xFFu), nsp_fp8_scale(e[u] >> 8)};
#pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        key[u][j] = nsp_fp8_decode(raw[u][j], scale[j >> 2]);
                    }
                }
            } else {
#pragma unroll
                for (int32_t u = 0; u < 2; ++u) {
                    const uint64_t addr = s_k[base + quad + 8 * u] + part * 16;
#pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        key[u][j] = nsp_load<nsp_h8>(addr + j * 64);
                    }
                }
            }
            // Not unrolled: one head's 64 query values fit beside the keys, two
            // heads' would spill.
#pragma nounroll
            for (int32_t h = 0; h < kHeads; ++h) {
                nsp_f4 qv[8][2];
#pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    const float* src = &s_q[h][32 * j + 8 * part];
                    qv[j][0] = *reinterpret_cast<const nsp_f4*>(src);
                    qv[j][1] = *reinterpret_cast<const nsp_f4*>(src + 4);
                }
#pragma unroll
                for (int32_t u = 0; u < 2; ++u) {
                    float p[8];
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        float s = 0.0f;
#pragma unroll
                        for (int32_t j = 0; j < 8; ++j) {
                            s = fmaf(qv[j][i >> 2][i & 3],
                                     static_cast<float>(key[u][j][i]), s);
                        }
                        p[i] = s;
                    }
                    const float score = nsp_quad_sum(p) * scale;
                    const int32_t s = base + quad + 8 * u;
                    // The four lanes hold equal scores: spread the stores.
                    if (part == ((h * 2 + u) & 3)) {
                        s_p[h][s] = score;
                    }
                    if (s < n) {
                        top[h] = fmaxf(top[h], score);
                    }
                }
            }
        }
#pragma unroll
        for (int32_t i = 0; i < kTouches; ++i) {
            nsp_keep(touched[i]);
        }
#pragma unroll
        for (int32_t h = 0; h < kHeads; ++h) {
            const float m = nsp_wave_max(top[h]);
            if (lane == 0) {
                s_max[h][wave] = m;
            }
        }
    }
    lds_barrier();

    // Softmax.  Waves 8h .. 8h + 7 own head h; thread t of a head adds cells
    // t, t + 256, ... and the 256 sums meet in halving order.
    {
        const int32_t h = tid >> 8;
        const int32_t t = tid & 255;
        float e[8];
        if (h < kHeads) {
            const float m = nsp_wave_max(s_max[h][lane & (kAttnWaves - 1)]);
            float sum = 0.0f;
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t s = t + i * 256;
                if (s < n) {
                    e[i] = expf(s_p[h][s] - m);
                    sum += e[i];
                }
            }
            s_red[h][t] = sum;
        }
        lds_barrier();
        if (h < kHeads) {
            const float inv = 1.0f / nsp_tree_sum_256(s_red[h]);
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t s = t + i * 256;
                if (s < n) {
                    s_p[h][s] = e[i] * inv;
                }
            }
        }
    }
    lds_barrier();

    // p.v
    if (wave >= kValueWaves) {
        return;
    }
    static_assert(kValueWaves * 32 * 2 == kValDim);
    const int32_t dim = tid * 2;
    const int32_t byte_offset = kFp8 ? dim : dim * 2;
    const int32_t group = dim / kGroup;
    const int32_t batches = (n + kValueBatch - 1) / kValueBatch;
    float acc[kHeads][2];
#pragma unroll
    for (int32_t h = 0; h < kHeads; ++h) {
        acc[h][0] = 0.0f;
        acc[h][1] = 0.0f;
    }
    uint32_t v0[kValueBatch];
    uint32_t v1[kValueBatch];
    nsp_load_values<kFp8>(s_v, 0, byte_offset, v0);
    if (batches > 1) nsp_load_values<kFp8>(s_v, 1, byte_offset, v1);
    for (int32_t b = 0; b < batches; b += 2) {
        nsp_add_batch<kHeads, kFp8>(s_p, s_v, group, b, n, v0, acc);
        if (b + 2 < batches) nsp_load_values<kFp8>(s_v, b + 2, byte_offset, v0);
        if (b + 1 >= batches) break;
        nsp_add_batch<kHeads, kFp8>(s_p, s_v, group, b + 1, n, v1, acc);
        if (b + 3 < batches) nsp_load_values<kFp8>(s_v, b + 3, byte_offset, v1);
    }
#pragma unroll
    for (int32_t h = 0; h < kHeads; ++h) {
        float* dst = out + q_base + h * kValDim + dim;
        dst[0] = acc[h][0];
        dst[1] = acc[h][1];
    }
}
// Read-only prompt attention over the indexer-selected cells.  The layout
// follows the RDNA4 prompt-attention design used by Strata's QSA path, adapted
// to this model's geometry (16 query heads sharing one 256-wide KV head):
// one block per query, four waves each owning 64 dimensions, and the 16 query
// heads in one 16x16 WMMA tile.  A 32-cell tile is scored by q.k WMMA, an
// online softmax produces p, and p.v WMMA accumulates the output.  q and p are
// split into FP16 hi+lo parts so the result keeps about 22 bits; K/V are the
// cache's rows, decoded to FP16 if they are FP8.  The selected-cell list and the
// K/V tables are read only.
constexpr int32_t kPromptCells = 32;
typedef _Float16 nano_pa_h8_t __attribute__((ext_vector_type(8)));
typedef float nano_pa_f8_t __attribute__((ext_vector_type(8)));

struct alignas(16) NanoPromptAttnSmem {
    float part[4][16][kPromptCells + 1];
    float p[16][kPromptCells + 1];
    _Float16 v[4][kPromptCells][64];
    int32_t valid[kPromptCells];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ nano_pa_f8_t nano_pa_wmma(
    nano_pa_h8_t a,
    nano_pa_h8_t b,
    nano_pa_f8_t c
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

template <bool kFp8>
__global__ __launch_bounds__(128) void nano_sparse_prompt_attention_wmma_kernel(
    const float* __restrict__ q,
    const uint32_t* __restrict__ indices,
    const int32_t* __restrict__ n_selected,
    const uint64_t* __restrict__ k_table,
    const uint64_t* __restrict__ v_table,
    float* __restrict__ out,
    int32_t index_stride,
    int32_t chunk_shift,
    int32_t top_k,
    float scale_log2
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int64_t qi = static_cast<int64_t>(blockIdx.x);
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
    const int32_t dim0 = warp * 64;
    using Rows = KvRows<kFp8, kKeyDim>;
    int32_t n = n_selected[qi];
    if (n > top_k) {
        n = top_k;
    }
    const size_t q_base = static_cast<size_t>(qi) * 16 * 256;
    const float* qp = q + q_base;
    if (n <= 0) {
        for (int32_t i = tid; i < 16 * 256; i += 128) {
            out[q_base + i] = 0.0f;
        }
        return;
    }

    __shared__ NanoPromptAttnSmem S;
    float qm = 0.0f;
    for (int32_t i = tid; i < 16 * 256; i += 128) {
        qm = fmaxf(qm, fabsf(qp[i]));
    }
    for (int32_t o = 16; o > 0; o >>= 1) {
        qm = fmaxf(qm, __shfl_xor(qm, o));
    }
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    if (tid < 16) {
        S.mrow[tid] = -INFINITY;
        S.lsum[tid] = 0.0f;
    }
    lds_barrier();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int32_t qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);
    }
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    nano_pa_h8_t qh[4];
    nano_pa_h8_t ql[4];
#pragma unroll
    for (int32_t kk = 0; kk < 4; ++kk) {
        float x[8];
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            x[i] = qp[col16 * 256 + dim0 + kk * 16 + half * 8 + i];
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - static_cast<float>(hi));
        }
    }

    nano_pa_f8_t acc[4];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        acc[j] = nano_pa_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const int32_t n_chunks = (n + kPromptCells - 1) / kPromptCells;
    for (int32_t ci = 0; ci < n_chunks; ++ci) {
        const int32_t c0 = ci * kPromptCells;
        const uint32_t* ids = indices + static_cast<size_t>(qi) * index_stride + c0;

        // Stage this wave's 64 V values for all 32 cells.
        {
            const int32_t c = c0 + lane;
            const bool valid = c < n;
            if (warp == 0) {
                S.valid[lane] = valid ? 1 : 0;
            }
            nsp_u4* dst = reinterpret_cast<nsp_u4*>(&S.v[warp][lane][0]);
            if (valid) {
                const uint32_t cell = ids[lane];
                const uint64_t chunk = v_table[cell >> chunk_shift];
                const uint32_t off = cell & ((1u << chunk_shift) - 1u);
                const uint64_t src =
                    chunk + off * Rows::kBytes + dim0 * (Rows::kBytes / kValDim);
                if constexpr (kFp8) {
                    const uint32_t e = nsp_load<uint8_t>(
                        Rows::exponents(chunk, off, chunk_shift) + dim0 / kGroup);
                    nsp_u4 raw[4];
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        raw[j] = nsp_load<nsp_u4>(src + j * 16);
                    }
                    const float scale = nsp_fp8_scale(e);
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        dst[2 * j] = __builtin_bit_cast(
                            nsp_u4, nsp_fp8_decode(raw[j].xy, scale));
                        dst[2 * j + 1] = __builtin_bit_cast(
                            nsp_u4, nsp_fp8_decode(raw[j].zw, scale));
                    }
                } else {
#pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        dst[j] = nsp_load<nsp_u4>(src + j * 16);
                    }
                }
            } else {
                const nsp_u4 zero = {0, 0, 0, 0};
#pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    dst[j] = zero;
                }
            }
        }

        // Fetch this lane's K fragments for the two 16-cell halves.
        nano_pa_h8_t kf[2][4];
#pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c = c0 + nt * 16 + col16;
            const bool valid = c < n;
            uint64_t krow = 0;
            uint32_t e = 0;
            if (valid) {
                const uint32_t cell = indices[static_cast<size_t>(qi) * index_stride + c];
                const uint64_t chunk = k_table[cell >> chunk_shift];
                const uint32_t off = cell & ((1u << chunk_shift) - 1u);
                krow = chunk + off * Rows::kBytes + dim0 * (Rows::kBytes / kKeyDim);
                if constexpr (kFp8) {
                    e = nsp_load<uint8_t>(
                        Rows::exponents(chunk, off, chunk_shift) + dim0 / kGroup);
                }
            }
#pragma unroll
            for (int32_t kk = 0; kk < 4; ++kk) {
                nano_pa_h8_t kv;
                if (valid) {
                    if constexpr (kFp8) {
                        kv = nsp_fp8_decode(
                            nsp_load<nsp_u2>(krow + kk * 16 + half * 8),
                            nsp_fp8_scale(e));
                    } else {
                        kv = nsp_load<nano_pa_h8_t>(krow + kk * 32 + half * 16);
                    }
                } else {
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        kv[i] = 0;
                    }
                }
                kf[nt][kk] = kv;
            }
        }

        // q.k, per wave (64 dimensions), with q hi+lo splitting.
#pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            nano_pa_f8_t s = nano_pa_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int32_t kk = 0; kk < 4; ++kk) {
                s = nano_pa_wmma(qh[kk], kf[nt][kk], s);
                s = nano_pa_wmma(ql[kk], kf[nt][kk], s);
            }
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                S.part[warp][half * 8 + i][nt * 16 + col16] = s[i];
            }
        }
        lds_barrier();

        // Online softmax over the 32 cells for the 16 query heads.
        {
            const int32_t r = tid >> 3;
            const int32_t sub = tid & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t c = sub * 4 + j;
                x[j] = S.valid[c]
                    ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) +
                       S.part[3][r][c]) * qdown
                    : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int32_t o = 1; o < 8; o <<= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, o));
            }
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int32_t o = 1; o < 8; o <<= 1) {
                sum += __shfl_xor(sum, o);
            }
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        lds_barrier();

        // p.v: p hi+lo against the FP16 V rows, four 16-dim tiles.
        nano_pa_f8_t tmp[4];
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            tmp[j] = nano_pa_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t cb = ks * 16 + half * 8;
            nano_pa_h8_t ah;
            nano_pa_h8_t al;
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const float pv = S.p[col16][cb + i];
                const _Float16 hi = (_Float16) pv;
                ah[i] = hi;
                al[i] = (_Float16) (pv - static_cast<float>(hi));
            }
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = j * 16 + col16;
                nano_pa_h8_t b;
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    b[i] = S.v[warp][cb + i][d];
                }
                tmp[j] = nano_pa_wmma(ah, b, tmp[j]);
                tmp[j] = nano_pa_wmma(al, b, tmp[j]);
            }
        }
        float a[8];
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            a[i] = S.alpha[half * 8 + i];
        }
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i]);
            }
        }
    }

    float inv[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const float l = S.lsum[half * 8 + i];
        inv[i] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t row = half * 8 + i;
            out[q_base + static_cast<size_t>(row) * 256 + dim0 + j * 16 + col16] =
                acc[j][i] * inv[i];
        }
    }
#endif
}

// Read-only WMMA indexer scores for a 16-query tile.  Each block scores 128
// keys (eight 16-key WMMA tiles); four waves own the four indexer heads, so
// the same staged FP16 key tile feeds all heads.  Scores have the exact
// reLU-per-head-weighted-sum form of the scalar indexer; q is split into FP16
// hi+lo parts, and FP8 keys are decoded to FP16 when they are staged.
struct alignas(16) NanoIndexerPromptSmem {
    float part[4][16][17];
    float w[16][4];
    _Float16 k[16][128];
    float qmax[4];
};

template <bool kFp8>
__global__ __launch_bounds__(128) void nano_sparse_indexer_scores_prompt_wmma_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const uint64_t* __restrict__ idx_table,
    float* __restrict__ scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_shift,
    float indexer_scale
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (queries <= 0 || queries > 16) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;

    __shared__ NanoIndexerPromptSmem S;
    float qm = 0.0f;
    for (int32_t i = tid; i < queries * 4 * 128; i += 128) {
        qm = fmaxf(qm, fabsf(iq[i]));
    }
    for (int32_t o = 16; o > 0; o >>= 1) {
        qm = fmaxf(qm, __shfl_xor(qm, o));
    }
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    if (tid < 64) {
        S.w[tid >> 2][tid & 3] = (tid >> 2 < queries) ? iw[tid] : 0.0f;
    }
    lds_barrier();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int32_t qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);
    }
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(indexer_scale, qe - 14);

    nano_pa_h8_t qh[8];
    nano_pa_h8_t ql[8];
    const int32_t head = warp;
#pragma unroll
    for (int32_t kk = 0; kk < 8; ++kk) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            float v = 0.0f;
            if (col16 < queries) {
                v = iq[(static_cast<size_t>(col16) * 4 + head) * 128 +
                       kk * 16 + half * 8 + i];
            }
            v *= qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - static_cast<float>(hi));
        }
    }

    const int32_t key_base0 = static_cast<int32_t>(blockIdx.x) * 128;
    for (int32_t tile = 0; tile < 8; ++tile) {
        const int32_t base = key_base0 + tile * 16;
        if (base >= n_total) {
            break;
        }
        // Vectorized stage of 16 FP16 key rows (128 dims each).
        {
            const int32_t key = tid >> 3;
            const int32_t part = tid & 7;
            const int32_t gkey = base + key;
            nsp_u4* dst = reinterpret_cast<nsp_u4*>(&S.k[key][part * 16]);
            nsp_u4 v0 = {0, 0, 0, 0};
            nsp_u4 v1 = {0, 0, 0, 0};
            if (gkey < n_total) {
                using Rows = KvRows<kFp8, kIdxDim>;
                const uint64_t chunk = idx_table[gkey >> chunk_shift];
                const uint32_t off = gkey & ((1 << chunk_shift) - 1);
                const uint64_t src = chunk +
                    static_cast<uint64_t>(off) * Rows::kBytes + part * (Rows::kBytes / 8);
                if constexpr (kFp8) {
                    const uint32_t e = nsp_load<uint8_t>(
                        Rows::exponents(chunk, off, chunk_shift));
                    const nsp_u4 raw = nsp_load<nsp_u4>(src);
                    const float scale = nsp_fp8_scale(e);
                    v0 = __builtin_bit_cast(nsp_u4, nsp_fp8_decode(raw.xy, scale));
                    v1 = __builtin_bit_cast(nsp_u4, nsp_fp8_decode(raw.zw, scale));
                } else {
                    v0 = nsp_load<nsp_u4>(src);
                    v1 = nsp_load<nsp_u4>(src + 16);
                }
            }
            dst[0] = v0;
            dst[1] = v1;
        }
        lds_barrier();
        nano_pa_f8_t s = nano_pa_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int32_t kk = 0; kk < 8; ++kk) {
            union {
                uint4 u;
                nano_pa_h8_t h;
            } kt;
            kt.u = *reinterpret_cast<const uint4*>(
                &S.k[col16][kk * 16 + half * 8]
            );
            s = nano_pa_wmma(qh[kk], kt.h, s);
            s = nano_pa_wmma(ql[kk], kt.h, s);
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            S.part[head][half * 8 + i][col16] = s[i];
        }
        lds_barrier();
        for (int32_t idx = tid; idx < 256; idx += 128) {
            const int32_t qr = idx >> 4;
            const int32_t kc = idx & 15;
            if (qr < queries && base + kc < n_total) {
                float score = 0.0f;
#pragma unroll
                for (int32_t h = 0; h < 4; ++h) {
                    score += fmaxf(S.part[h][qr][kc], 0.0f) * S.w[qr][h];
                }
                scores[static_cast<size_t>(qr) * score_stride + base + kc] =
                    score * qdown;
            }
        }
        lds_barrier();
    }
#endif
}

// log2 of a power-of-two chunk size, or -1.
int32_t chunk_shift_of(int32_t chunk_size) {
    if (chunk_size < 32 || (chunk_size & (chunk_size - 1)) != 0) {
        return -1;
    }
    int32_t shift = 0;
    while ((1 << shift) < chunk_size) {
        ++shift;
    }
    return shift;
}

} // namespace

extern "C" {

int32_t my_hip_nano_sparse_layernorm_q8_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float*       out,
    uint8_t*     out_q8,
    int32_t      rows,
    int32_t      n,
    float        eps,
    void*        stream
) {
    if (rows <= 0 || n <= 0 || n > kNormBlock * kNormMaxPerThread || eps < 0.0f ||
        (out == nullptr && out_q8 == nullptr) || (out_q8 != nullptr && n % 32 != 0)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    // 128 (indexer key), 3072 (model width), anything else.
    auto* kernel = n <= 256 ? nano_sparse_layernorm_kernel<1>
                 : n <= 3072 ? nano_sparse_layernorm_kernel<12>
                             : nano_sparse_layernorm_kernel<kNormMaxPerThread>;
    hipLaunchKernelGGL(
        kernel,
        dim3(rows), dim3(kNormBlock), 0, static_cast<hipStream_t>(stream),
        x, weight, bias, out, reinterpret_cast<nano_wave::Q81*>(out_q8), rows, n, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float*       out,
    int32_t      rows,
    int32_t      n,
    float        eps,
    void*        stream
) {
    return my_hip_nano_sparse_layernorm_q8_f32(
        x, weight, bias, out, nullptr, rows, n, eps, stream);
}

int32_t my_hip_nano_sparse_norm_store_kv(
    const float* k,
    const float* v,
    const float* idx_k_raw,
    const float* norm_w,
    const float* norm_b,
    const uint64_t* k_table,
    const uint64_t* v_table,
    const uint64_t* idx_table,
    float*  idx_out,
    int32_t token_start,
    int32_t t,
    int32_t chunk_size,
    int32_t kv_fp8,
    float   eps,
    void*   stream
) {
    const int32_t shift = chunk_shift_of(chunk_size);
    if (token_start < 0 || t <= 0 || shift < 0 || eps < 0.0f ||
        norm_w == nullptr || norm_b == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    auto* kernel = kv_fp8 != 0 ? nano_sparse_store_kv_kernel<true, true>
                               : nano_sparse_store_kv_kernel<true, false>;
    hipLaunchKernelGGL(
        kernel,
        dim3(t), dim3(kNormBlock), 0, static_cast<hipStream_t>(stream),
        k, v, idx_k_raw, norm_w, norm_b, k_table, v_table, idx_table, idx_out,
        token_start, t, shift, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_store_kv(
    const float* k,
    const float* v,
    const float* idx_k,
    const uint64_t* k_table,
    const uint64_t* v_table,
    const uint64_t* idx_table,
    int32_t token_start,
    int32_t t,
    int32_t chunk_size,
    int32_t kv_fp8,
    void*   stream
) {
    const int32_t shift = chunk_shift_of(chunk_size);
    if (token_start < 0 || t <= 0 || shift < 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const float* none = nullptr;
    float* no_out = nullptr;
    auto* kernel = kv_fp8 != 0 ? nano_sparse_store_kv_kernel<false, true>
                               : nano_sparse_store_kv_kernel<false, false>;
    hipLaunchKernelGGL(
        kernel,
        dim3(t), dim3(kNormBlock), 0, static_cast<hipStream_t>(stream),
        k, v, idx_k, none, none, k_table, v_table, idx_table, no_out,
        token_start, t, shift, 0.0f
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_topk_f32(
    const float* scores,
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint32_t* out_indices,
    int32_t   queries,
    int32_t   score_stride,
    int32_t   k,
    void*     stream
) {
    if (queries <= 0 || k <= 0 || score_stride < k ||
        score_stride > kRun * kMaxRuns) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (n_allowed == nullptr && (fixed_n < k || fixed_n > score_stride)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_sparse_topk_kernel,
        dim3(queries), dim3(kTopKBlock), 0, static_cast<hipStream_t>(stream),
        scores, n_allowed, fixed_n, out_indices, queries, score_stride, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

// The multi-block top-k uses one device-resident scratch buffer.  The host
// wrapper calls my_hip_nano_sparse_topk_multi_prepare at model load, before
// any graph capture, so the top-k call itself never allocates or memsets.
// Only that one compute stream uses the buffer.  A call on any other stream,
// or a call before prepare, falls back to the single-block kernel so it cannot
// race on shared scratch.
static uint32_t* multi_scratch = nullptr;
static hipStream_t multi_scratch_stream = nullptr;

int32_t my_hip_nano_sparse_topk_multi_prepare(void* stream)
{
    if (multi_scratch != nullptr) {
        return static_cast<int32_t>(hipSuccess);
    }
    const hipStream_t s = static_cast<hipStream_t>(stream);
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    hipError_t err = hipStreamIsCapturing(s, &capture);
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    if (capture != hipStreamCaptureStatusNone) {
        return static_cast<int32_t>(hipErrorStreamCaptureUnsupported);
    }
    void* allocated = nullptr;
    err = hipMalloc(
        &allocated, static_cast<size_t>(kMultiScratchWords) * sizeof(uint32_t));
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    err = hipMemset(
        allocated, 0, static_cast<size_t>(kMultiScratchWords) * sizeof(uint32_t));
    if (err != hipSuccess) {
        (void)hipFree(allocated);
        return static_cast<int32_t>(err);
    }
    multi_scratch = static_cast<uint32_t*>(allocated);
    multi_scratch_stream = s;
    return static_cast<int32_t>(hipSuccess);
}

int32_t my_hip_nano_sparse_topk_multi_f32(
    const float* scores,
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint32_t* out_indices,
    int32_t queries,
    int32_t score_stride,
    int32_t k,
    void* stream
) {
    if (queries <= 0 || k <= 0 || score_stride < k ||
        score_stride > kRun * kMaxRuns) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (n_allowed == nullptr && (fixed_n < k || fixed_n > score_stride)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (queries != 1 || n_allowed != nullptr || fixed_n <= k) {
        return my_hip_nano_sparse_topk_f32(
            scores, n_allowed, fixed_n, out_indices, queries, score_stride, k, stream);
    }

    if (multi_scratch == nullptr ||
        static_cast<hipStream_t>(stream) != multi_scratch_stream) {
        return my_hip_nano_sparse_topk_f32(
            scores, n_allowed, fixed_n, out_indices, queries, score_stride, k, stream);
    }

    uint32_t* hist0 = multi_scratch;
    uint32_t* hist1 = hist0 + kMultiHist0Bins;
    uint32_t* hist2 = hist1 + kMultiHist1Bins;
    uint32_t* control = multi_scratch + kMultiControlOffset;
    uint32_t* run_above = multi_scratch + kMultiRunAboveOffset;
    uint32_t* run_equal = multi_scratch + kMultiRunEqualOffset;

    int32_t blocks = (fixed_n + 2047) / 2048;
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > 256) {
        blocks = 256;
    }
    const dim3 grid(static_cast<unsigned int>(blocks));
    const dim3 block(kMultiBlock);
    const hipStream_t s = static_cast<hipStream_t>(stream);

    hipLaunchKernelGGL(
        (nano_sparse_topk_multi_hist_kernel<21, 11>),
        grid, block, 0, s,
        scores, fixed_n, hist0, control
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipLaunchKernelGGL(
        (nano_sparse_topk_multi_select_kernel<2048, 0, 0>),
        dim3(1), block, 0, s,
        hist0, control, static_cast<uint32_t>(k)
    );
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipLaunchKernelGGL(
        (nano_sparse_topk_multi_hist_kernel<10, 11>),
        grid, block, 0, s,
        scores, fixed_n, hist1, control
    );
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipLaunchKernelGGL(
        (nano_sparse_topk_multi_select_kernel<2048, 11, 1>),
        dim3(1), block, 0, s,
        hist1, control, 0u
    );
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipLaunchKernelGGL(
        (nano_sparse_topk_multi_hist_kernel<0, 10>),
        grid, block, 0, s,
        scores, fixed_n, hist2, control
    );
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipLaunchKernelGGL(
        (nano_sparse_topk_multi_select_kernel<1024, 10, 2>),
        dim3(1), block, 0, s,
        hist2, control, 0u
    );
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipLaunchKernelGGL(
        nano_sparse_topk_multi_count_kernel,
        grid, block, 0, s,
        scores, fixed_n, control, run_above, run_equal
    );
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipLaunchKernelGGL(
        nano_sparse_topk_multi_write_kernel,
        grid, block, 0, s,
        scores, out_indices, fixed_n, control, run_above, run_equal
    );
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    return static_cast<int32_t>(hipSuccess);
}

// The full selection now scans each score five times whatever the context, so
// the sampled prefilter has nothing left to save.  This entry keeps its ABI:
// `candidate_keys` is not touched and every candidate count reads 0.
int32_t my_hip_nano_sparse_topk_prefilter_f32(
    const float* scores,
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint64_t* /* candidate_keys */,
    int32_t /* candidate_capacity */,
    uint32_t* out_indices,
    int32_t queries,
    int32_t score_stride,
    int32_t k,
    int32_t /* sample_stride */,
    uint32_t* candidate_counts,
    void* stream
) {
    if (candidate_counts != nullptr && queries > 0) {
        hipLaunchKernelGGL(
            nano_sparse_zero_counts_kernel,
            dim3((queries + 31) / 32), dim3(32), 0, static_cast<hipStream_t>(stream),
            candidate_counts, queries
        );
    }
    return my_hip_nano_sparse_topk_f32(
        scores, n_allowed, fixed_n, out_indices, queries, score_stride, k, stream);
}

int32_t my_hip_nano_sparse_indexer_scores_f32(
    const float* q,
    const float* weights,
    const uint64_t* idx_table,
    float* scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    int32_t kv_fp8,
    float weight_scale,
    void* stream
) {
    const int32_t shift = chunk_shift_of(chunk_size);
    if (queries <= 0 || queries > kMaxQueries || n_total <= 0 ||
        score_stride < n_total || shift < 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    // About 112 blocks (two per compute unit) once the context is long enough,
    // so the copy of the queries into shared memory stays a small part.
    const int32_t steps = (n_total + kScanKeys - 1) / kScanKeys;
    const int32_t rounds = steps < 112 ? 1 : (steps + 111) / 112;
    hipLaunchKernelGGL(
        kv_fp8 != 0 ? nano_sparse_indexer_scores_kernel<true>
                    : nano_sparse_indexer_scores_kernel<false>,
        dim3((steps + rounds - 1) / rounds), dim3(kScanBlock), 0,
        static_cast<hipStream_t>(stream),
        q, weights, idx_table, scores,
        queries, score_stride, n_total, shift, rounds, weight_scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_indexer_scores_list_f32(
    const float* q,
    const float* weights,
    const uint64_t* idx_table,
    const uint32_t* list,
    int32_t m,
    int32_t first_new,
    int32_t n_cand,
    float* scores,
    int32_t chunk_size,
    int32_t kv_fp8,
    float weight_scale,
    void* stream
) {
    const int32_t shift = chunk_shift_of(chunk_size);
    if (n_cand <= 0 || m < 0 || m > n_cand || first_new < 0 || shift < 0 ||
        (m > 0 && list == nullptr)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int32_t steps = (n_cand + kScanKeys - 1) / kScanKeys;
    const int32_t rounds = steps < 112 ? 1 : (steps + 111) / 112;
    hipLaunchKernelGGL(
        kv_fp8 != 0 ? nano_sparse_indexer_scores_list_kernel<true>
                    : nano_sparse_indexer_scores_list_kernel<false>,
        dim3((steps + rounds - 1) / rounds), dim3(kScanBlock), 0,
        static_cast<hipStream_t>(stream),
        q, weights, idx_table, list, m, first_new, n_cand, scores, shift, rounds, weight_scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_candidates_to_cells_u32(
    uint32_t* selected,
    const uint32_t* list,
    int32_t m,
    int32_t first_new,
    int32_t k,
    void* stream
) {
    if (k <= 0 || m < 0 || first_new < 0 || (m > 0 && list == nullptr)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_sparse_candidates_to_cells_kernel,
        dim3((k + 255) / 256), dim3(256), 0, static_cast<hipStream_t>(stream),
        selected, list, m, first_new, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_count_common_u32(
    const uint32_t* a,
    const uint32_t* b,
    int32_t k,
    uint32_t* count,
    void* stream
) {
    if (k <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        nano_sparse_count_common_kernel,
        dim3((k + 255) / 256), dim3(256), 0, static_cast<hipStream_t>(stream),
        a, b, k, count
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_fill_dense_indices_u32(
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint32_t* out,
    int32_t queries,
    int32_t stride,
    int32_t k,
    void* stream
) {
    if (queries <= 0 || stride < k || k <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid(queries);
    hipLaunchKernelGGL(
        nano_sparse_fill_indices_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        n_allowed, fixed_n, out, queries, stride, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_attention_f32(
    const float* q,
    const uint32_t* indices,
    const int32_t* n_selected,
    int32_t fixed_n_selected,
    const uint64_t* k_table,
    const uint64_t* v_table,
    float* out,
    int32_t queries,
    int32_t n_head,
    int32_t index_stride,
    int32_t chunk_size,
    int32_t kv_fp8,
    float scale,
    void* stream
) {
    const int32_t shift = chunk_shift_of(chunk_size);
    if (queries <= 0 || n_head <= 0 || index_stride < kTopK || shift < 0 ||
        (indices == nullptr && chunk_size < kTopK)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (n_selected == nullptr &&
        (fixed_n_selected <= 0 || fixed_n_selected > kTopK)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    // One token: a block per head, to use more compute units.  A verify batch
    // has blocks to spare; there two heads share the rows they read.  Both
    // forms give a head the same bits.
    const int32_t heads = queries > 1 && n_head % 2 == 0 ? 2 : 1;
    auto* kernel = heads == 2 ? nano_sparse_attention_kernel<2, false>
                              : nano_sparse_attention_kernel<1, false>;
    if (kv_fp8 != 0) {
        kernel = heads == 2 ? nano_sparse_attention_kernel<2, true>
                            : nano_sparse_attention_kernel<1, true>;
    }
    hipLaunchKernelGGL(
        kernel,
        dim3(n_head / heads, queries), dim3(kAttnBlock), 0,
        static_cast<hipStream_t>(stream),
        q, indices, n_selected, fixed_n_selected,
        k_table, v_table, out,
        n_head, index_stride, shift, scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_prompt_attention_f32(
    const float* q,
    const uint32_t* indices,
    const int32_t* n_selected,
    const uint64_t* k_table,
    const uint64_t* v_table,
    float* out,
    int32_t queries,
    int32_t n_head,
    int32_t index_stride,
    int32_t chunk_size,
    int32_t kv_fp8,
    float scale_log2,
    void* stream
) {
    if (q == nullptr || indices == nullptr || n_selected == nullptr ||
        k_table == nullptr || v_table == nullptr || out == nullptr ||
        queries <= 0 || n_head != 16 || index_stride < kTopK ||
        chunk_shift_of(chunk_size) < 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned int>(queries));
    hipLaunchKernelGGL(
        kv_fp8 != 0 ? nano_sparse_prompt_attention_wmma_kernel<true>
                    : nano_sparse_prompt_attention_wmma_kernel<false>,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, indices, n_selected, k_table, v_table, out,
        index_stride, chunk_shift_of(chunk_size), kTopK, scale_log2
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_indexer_scores_prompt_wmma_f32(
    const float* iq,
    const float* iw,
    const uint64_t* idx_table,
    float* scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    int32_t kv_fp8,
    float indexer_scale,
    void* stream
) {
    if (iq == nullptr || iw == nullptr || idx_table == nullptr ||
        scores == nullptr || queries <= 0 || queries > 16 ||
        score_stride < n_total || n_total <= 0 ||
        chunk_shift_of(chunk_size) < 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned int>((n_total + 127) / 128));
    hipLaunchKernelGGL(
        kv_fp8 != 0 ? nano_sparse_indexer_scores_prompt_wmma_kernel<true>
                    : nano_sparse_indexer_scores_prompt_wmma_kernel<false>,
        grid, block, 0, static_cast<hipStream_t>(stream),
        iq, iw, idx_table, scores, queries, score_stride, n_total,
        chunk_shift_of(chunk_size), indexer_scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
