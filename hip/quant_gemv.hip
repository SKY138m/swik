// Quantized matrix x Q8_1 activations for decode and speculative verify.
//
//   y[t, row] = sum_k W[row, k] * X[t, k],  1..=16 tokens per pass
//
// One wave owns `rows_per_wave` consecutive rows and walks each of them four
// superblocks at a time (see quant_sb32.h).  Every token count uses the same
// lane layout and the same reduction order, so a row computed alone and the
// same row computed inside a batch have the same bits.
//
// `quant_gemv_multi_kernel` runs up to eight matrices in one launch.  The
// matrices may differ in format, size and input; each workgroup looks up which
// matrix it belongs to.

#include "quant_sb32.h"

namespace {

using namespace sb32;

constexpr int kMaxJobs = 8;

struct GemvJob {
    const uint8_t* w;
    const Q81*     x; // [m, k / 32]
    float*         y; // [m, n]
    int32_t        qt;
    int32_t        n;
    int32_t        k;
    int32_t        wg0; // first workgroup of this matrix
};

struct GemvJobs {
    GemvJob job[kMaxJobs];
    int32_t count;
    int32_t m;
    int32_t rows_per_wave;
};

// Exchange through LDS only: __syncthreads() would also wait for global loads
// and empty the L0 cache.
__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
#if defined(SB32_GFX12_ASM)
    // Some LLVM versions let the barrier pass while LDS stores are still on
    // their way when the fence is local only.
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
#endif
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Compute rows [row0, row0 + rows) for tokens [m0, m0 + m_rem).  R rows are
// decoded together so that wide batches read each activation block once per R
// rows.
template <int QT, int MT, int R>
__device__ __forceinline__ void gemv_rows(
    const Q81* __restrict__     x,
    const uint8_t* __restrict__ w,
    float* __restrict__         y,
    int m0, int m_rem, int n, int k, int row0, int rows,
    const uint64_t* lut
) {
    constexpr int kSubs = block_subs(QT);
    constexpr int kBytes = block_bytes(QT);
    const int lane = threadIdx.x & 31;
    const int subs = k >> 5;
    const int steps = (subs + 31) >> 5;
    const size_t row_bytes = static_cast<size_t>(subs / kSubs) * kBytes;
    const int i = lane % kSubs;
    const int first_block = lane / kSubs;

    for (int r0 = row0; r0 < row0 + rows && r0 < n; r0 += R) {
        const uint8_t* b[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = r0 + r < n ? r0 + r : n - 1;
            b[r] = w + static_cast<size_t>(row) * row_bytes + first_block * kBytes;
        }
        float acc[R][MT];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
        }
        const auto step = [&](int s) __attribute__((always_inline)) {
            Weights32 ww[R];
#pragma unroll
            for (int r = 0; r < R; ++r) ww[r] = decode<QT>(b[r], i, lut);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < m_rem) {
                    const Q81 xb = load_x(x + static_cast<size_t>(m0 + t) * subs + 32 * s + lane);
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r][t] = accumulate<QT>(ww[r], xb, acc[r][t]);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) b[r] += (32 / kSubs) * kBytes;
        };
        if constexpr (MT <= 4) {
            // Only the last step can leave lanes idle: the others need no test.
            const int full = subs >> 5;
            for (int s = 0; s < full; ++s) step(s);
            if (32 * full + lane < subs) step(full);
        } else {
            // One copy of the wide step keeps the kernel small.
            for (int s = 0; s < steps; ++s) {
                if (32 * s + lane < subs) step(s);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < m_rem) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float sum = sum32(acc[r][t]);
                    if (lane == 0 && r0 + r < n) {
                        y[static_cast<size_t>(m0 + t) * n + r0 + r] = sum;
                    }
                }
            }
        }
    }
}

// Rows decoded together: wide batches are limited by activation reads.
constexpr int rows_together(int mt) { return mt >= 8 ? 2 : 1; }

template <int QT, int MT>
__global__ __launch_bounds__(256) void quant_gemv_kernel(
    const Q81* __restrict__     x,
    const uint8_t* __restrict__ w,
    float* __restrict__         y,
    int32_t                     m,
    int32_t                     n,
    int32_t                     k,
    int32_t                     rows_per_wave
) {
    __shared__ uint64_t s_lut[lut_bytes(QT) ? lut_bytes(QT) / 8 : 1];
    if constexpr (lut_bytes(QT) != 0) {
        fill_lut(QT, s_lut);
        lds_barrier();
    }
    const int m0 = static_cast<int>(blockIdx.y) * MT;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * rows_per_wave;
    if (m0 >= m || row0 >= n) return;
    gemv_rows<QT, MT, rows_together(MT)>(
        x, w, y, m0, m - m0 < MT ? m - m0 : MT, n, k, row0, rows_per_wave, s_lut);
}

template <int MT>
__global__ __launch_bounds__(256) void quant_gemv_multi_kernel(GemvJobs jobs) {
    __shared__ uint64_t s_lut[1024];
    int id = 0;
    while (id + 1 < jobs.count && static_cast<int>(blockIdx.x) >= jobs.job[id + 1].wg0) ++id;
    const GemvJob j = jobs.job[id];

    if (lut_bytes(j.qt) != 0) {
        fill_lut(j.qt, s_lut);
        lds_barrier();
    }

    const int m0 = static_cast<int>(blockIdx.y) * MT;
    const int rows = jobs.rows_per_wave;
    const int row0 = ((static_cast<int>(blockIdx.x) - j.wg0) * 8 + (threadIdx.x >> 5)) * rows;
    if (m0 >= jobs.m || row0 >= j.n) return;
    const int m_rem = jobs.m - m0 < MT ? jobs.m - m0 : MT;
    constexpr int R = rows_together(MT);
    switch (j.qt) {
#define SWIK_GEMV_CASE(QT) \
        case QT: gemv_rows<QT, MT, R>(j.x, j.w, j.y, m0, m_rem, j.n, j.k, row0, rows, s_lut); break;
        SWIK_GEMV_CASE(kQ8_0)
        SWIK_GEMV_CASE(kQ2_0)
        SWIK_GEMV_CASE(kQ2_K)
        SWIK_GEMV_CASE(kQ3_K)
        SWIK_GEMV_CASE(kQ4_K)
        SWIK_GEMV_CASE(kIQ1_S)
        SWIK_GEMV_CASE(kIQ1_M)
        SWIK_GEMV_CASE(kIQ2_XXS)
        SWIK_GEMV_CASE(kIQ2_XS)
        SWIK_GEMV_CASE(kIQ2_S)
        SWIK_GEMV_CASE(kIQ3_XXS)
        SWIK_GEMV_CASE(kIQ3_S)
        SWIK_GEMV_CASE(kIQ4_XS)
        SWIK_GEMV_CASE(kRP2_IQ1)
#undef SWIK_GEMV_CASE
        default: break;
    }
}

// Rows per wave.  More rows spread the table fill over more work; fewer rows
// keep enough waves to fill the GPU (about 1800-2000 wave slots) a few times.
int pick_rows_per_wave(int64_t rows, int m) {
    int r = 1;
    while (r < 8 && rows / (2 * r) >= 6144) r *= 2;
    return m > 4 && r < 2 ? 2 : r;
}

bool valid_shape(int32_t qt, int32_t n, int32_t k) {
    return block_bytes(qt) > 0 && n > 0 && k > 0 && k % (32 * block_subs(qt)) == 0;
}

template <int MT>
int32_t launch_one(
    const Q81* x, const uint8_t* w, float* y, int32_t qt, int32_t m, int32_t n, int32_t k,
    hipStream_t s
) {
    const int rpw = pick_rows_per_wave(n, m);
    const dim3 block(256);
    const dim3 grid((n + 8 * rpw - 1) / (8 * rpw), (m + MT - 1) / MT);
    switch (qt) {
#define SWIK_GEMV_CASE(QT) \
        case QT: hipLaunchKernelGGL((quant_gemv_kernel<QT, MT>), grid, block, 0, s, x, w, y, m, n, k, rpw); break;
        SWIK_GEMV_CASE(kQ8_0)
        SWIK_GEMV_CASE(kQ2_0)
        SWIK_GEMV_CASE(kQ2_K)
        SWIK_GEMV_CASE(kQ3_K)
        SWIK_GEMV_CASE(kQ4_K)
        SWIK_GEMV_CASE(kIQ1_S)
        SWIK_GEMV_CASE(kIQ1_M)
        SWIK_GEMV_CASE(kIQ2_XXS)
        SWIK_GEMV_CASE(kIQ2_XS)
        SWIK_GEMV_CASE(kIQ2_S)
        SWIK_GEMV_CASE(kIQ3_XXS)
        SWIK_GEMV_CASE(kIQ3_S)
        SWIK_GEMV_CASE(kIQ4_XS)
        SWIK_GEMV_CASE(kRP2_IQ1)
#undef SWIK_GEMV_CASE
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

} // namespace

extern "C" {

// y[m, n] = X[m, k] * W[n, k]^T.  A token's row has the same bits for every m.
int32_t my_hip_quant_gemv_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
) {
    if (x_q8_1 == nullptr || w == nullptr || y == nullptr || m <= 0 ||
        !valid_shape(ggml_type, n, k)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const Q81* x = reinterpret_cast<const Q81*>(x_q8_1);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (m == 1) return launch_one<1>(x, w, y, ggml_type, m, n, k, s);
    if (m <= 4) return launch_one<4>(x, w, y, ggml_type, m, n, k, s);
    if (m <= 8) return launch_one<8>(x, w, y, ggml_type, m, n, k, s);
    return launch_one<16>(x, w, y, ggml_type, m, n, k, s);
}

// `count` independent products in one launch: y[i][m, n[i]] = x[i] * w[i]^T.
int32_t my_hip_quant_gemv_multi_f32(
    const uint8_t* const* x_q8_1,
    const uint8_t* const* w,
    float* const*         y,
    const int32_t*        ggml_type,
    const int32_t*        n,
    const int32_t*        k,
    int32_t               count,
    int32_t               m,
    void*                 stream
) {
    if (count <= 0 || count > kMaxJobs || m <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (count == 1) {
        return my_hip_quant_gemv_f32(x_q8_1[0], w[0], y[0], ggml_type[0], m, n[0], k[0], stream);
    }
    GemvJobs jobs = {};
    int64_t rows = 0;
    for (int i = 0; i < count; ++i) {
        if (x_q8_1[i] == nullptr || w[i] == nullptr || y[i] == nullptr ||
            !valid_shape(ggml_type[i], n[i], k[i])) {
            return static_cast<int32_t>(hipErrorInvalidValue);
        }
        rows += n[i];
    }
    const int rpw = pick_rows_per_wave(rows, m);
    int wg = 0;
    for (int i = 0; i < count; ++i) {
        jobs.job[i] = GemvJob{
            w[i], reinterpret_cast<const Q81*>(x_q8_1[i]), y[i], ggml_type[i], n[i], k[i], wg};
        wg += (n[i] + 8 * rpw - 1) / (8 * rpw);
    }
    jobs.count = count;
    jobs.m = m;
    jobs.rows_per_wave = rpw;
    const dim3 block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (m == 1) {
        hipLaunchKernelGGL((quant_gemv_multi_kernel<1>), dim3(wg), block, 0, s, jobs);
    } else if (m <= 4) {
        hipLaunchKernelGGL((quant_gemv_multi_kernel<4>), dim3(wg), block, 0, s, jobs);
    } else if (m <= 8) {
        hipLaunchKernelGGL((quant_gemv_multi_kernel<8>), dim3(wg), block, 0, s, jobs);
    } else {
        hipLaunchKernelGGL((quant_gemv_multi_kernel<16>), dim3(wg, (m + 15) / 16), block, 0, s, jobs);
    }
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
