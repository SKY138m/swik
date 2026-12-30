// Reference multi-token matrix multiplication kernels for RDNA4 (HIP C++).
//
// Computes:  Y[m, n] = sum_{k=0..K-1} X[m, k] * W[n, k]
//   - X : [M, K] row-major (M = batch/prefill token count >= 1)
//   - W : [N, K] row-major (GGUF linear weight layout: out_features x in_features)
//   - Y : [M, N] row-major
//
// Design:
//   - One wavefront (32 threads on RDNA4 / 64 on CDNA) computes one output element Y[m, n].
//   - Lanes stride across K in coalesced steps of `warpSize`, accumulate in `float`,
//     then reduce across the wavefront via `__shfl_down`.
//   - Correctness and readability first; tiling / WMMA / vectorized loads come later.

#include "kernels.h"
#include "wmma_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Workgroup barrier for data exchanged through LDS (__shared__) only.
// __syncthreads() also orders global memory: on RDNA4 in WGP mode that waits for
// in-flight global loads and runs `global_inv`, which empties the CU's L0 cache.
#if defined(__AMDGCN__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define LDS_WAIT() __asm__ volatile("s_wait_dscnt 0x0" ::: "memory")
#else
#define LDS_WAIT()
#endif
#define LDS_BARRIER()                                               \
    do {                                                            \
        /* Some LLVM versions drop this wait from a "local" fence on gfx12. */ \
        LDS_WAIT();                                                 \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
        __builtin_amdgcn_s_barrier();                               \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
    } while (0)

namespace {

constexpr int kWavesPerBlock = 8; // 8 waves * 32 lanes = 256 threads/block on RDNA4

__device__ __forceinline__ float wave_reduce_sum(float val) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset);
    }
    return val;
}

__global__ void matmul_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__       y,
    int32_t                   m,
    int32_t                   n,
    int32_t                   k
) {
    const int lane     = threadIdx.x & (warpSize - 1);
    const int wave_id  = threadIdx.x / warpSize;
    const int out_n    = blockIdx.x * kWavesPerBlock + wave_id;
    const int tok_m    = blockIdx.y;

    if (out_n >= n || tok_m >= m) {
        return;
    }

    const float* x_row = x + static_cast<size_t>(tok_m) * k;
    const float* w_row = w + static_cast<size_t>(out_n) * k;

    float acc = 0.0f;
    for (int i = lane; i < k; i += warpSize) {
        acc += x_row[i] * w_row[i];
    }

    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(tok_m) * n + out_n] = acc;
    }
}

__global__ void matmul_w16a32_kernel(
    const float* __restrict__  x,
    const __half* __restrict__ w,
    float* __restrict__        y,
    int32_t                    m,
    int32_t                    n,
    int32_t                    k
) {
    const int lane     = threadIdx.x & (warpSize - 1);
    const int wave_id  = threadIdx.x / warpSize;
    const int out_n    = blockIdx.x * kWavesPerBlock + wave_id;
    const int tok_m    = blockIdx.y;

    if (out_n >= n || tok_m >= m) {
        return;
    }

    const float*  x_row = x + static_cast<size_t>(tok_m) * k;
    const __half* w_row = w + static_cast<size_t>(out_n) * k;

    float acc = 0.0f;
    for (int i = lane; i < k; i += warpSize) {
        acc += x_row[i] * __half2float(w_row[i]);
    }

    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(tok_m) * n + out_n] = acc;
    }
}

// Vectorized 128-bit (uint4 = 8x half, float4 x 2) GEMV for M == 1 decode:
//   - 1 wave32 computes 4 output rows simultaneously, sharing X loads in registers.
//   - 4 waves/block (128 threads) -> 16 output rows/block.
constexpr int kGemvWavesPerBlock = 4;
constexpr int kGemvRowsPerWave   = 4;

__global__ void matmul_w16a32_gemv_vec8_kernel(
    const float* __restrict__  x,
    const __half* __restrict__ w,
    float* __restrict__        y,
    int32_t                    n,
    int32_t                    k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row0    = (blockIdx.x * kGemvWavesPerBlock + wave_id) * kGemvRowsPerWave;
    if (row0 >= n) {
        return;
    }

    const int k8 = k >> 3; // number of 8-element chunks
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const bool has1 = (row0 + 1) < n;
    const bool has2 = (row0 + 2) < n;
    const bool has3 = (row0 + 3) < n;

    const uint4* w0 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row0) * k);
    const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(row0 + 1) * k) : w0;
    const uint4* w2 = has2 ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(row0 + 2) * k) : w0;
    const uint4* w3 = has3 ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(row0 + 3) * k) : w0;

    auto dot8 = [](uint4 w_pack, float4 xa, float4 xb) -> float {
        const __half2* h2 = reinterpret_cast<const __half2*>(&w_pack);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        float s = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, f1.y * xa.w)));
        s       = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, s))));
        return s;
    };

    for (int i = lane; i < k8; i += 32) {
        const float4 xa = x4[i * 2];
        const float4 xb = x4[i * 2 + 1];
        acc0 += dot8(w0[i], xa, xb);
        if (has1) acc1 += dot8(w1[i], xa, xb);
        if (has2) acc2 += dot8(w2[i], xa, xb);
        if (has3) acc3 += dot8(w3[i], xa, xb);
    }

    acc0 = wave_reduce_sum(acc0);
    if (has1) acc1 = wave_reduce_sum(acc1);
    if (has2) acc2 = wave_reduce_sum(acc2);
    if (has3) acc3 = wave_reduce_sum(acc3);

    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
        if (has2) y[row0 + 2] = acc2;
        if (has3) y[row0 + 3] = acc3;
    }
}

// 2-row-per-wave vectorized GEMV for M == 1 when N in [2048, 8192]:
// Shares X loads across 2 output rows (halving X L2 traffic) while still launching
// 256..1024 blocks to saturate all 56 CUs on RDNA4.
__global__ __launch_bounds__(128) void matmul_w16a32_gemv_vec8_2row_kernel(
    const float* __restrict__  x,
    const __half* __restrict__ w,
    float* __restrict__        y,
    int32_t                    n,
    int32_t                    k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= n) {
        return;
    }

    const int k8 = k >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const bool has1  = (row0 + 1) < n;
    const uint4* w0  = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row0) * k);
    const uint4* w1  = has1 ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(row0 + 1) * k) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const float4 xa = x4[i * 2];
        const float4 xb = x4[i * 2 + 1];

        const uint4 p0 = w0[i];
        const __half2* h0 = reinterpret_cast<const __half2*>(&p0);
        float2 f0 = __half22float2(h0[0]);
        float2 f1 = __half22float2(h0[1]);
        float2 f2 = __half22float2(h0[2]);
        float2 f3 = __half22float2(h0[3]);
        acc0 = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc0))));
        acc0 = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc0))));

        if (has1) {
            const uint4 p1 = w1[i];
            const __half2* h1 = reinterpret_cast<const __half2*>(&p1);
            float2 g0 = __half22float2(h1[0]);
            float2 g1 = __half22float2(h1[1]);
            float2 g2 = __half22float2(h1[2]);
            float2 g3 = __half22float2(h1[3]);
            acc1 = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, acc1))));
            acc1 = fmaf(g2.x, xb.x, fmaf(g2.y, xb.y, fmaf(g3.x, xb.z, fmaf(g3.y, xb.w, acc1))));
        }
    }

    acc0 = wave_reduce_sum(acc0);
    if (has1) acc1 = wave_reduce_sum(acc1);
    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
    }
}

// High-occupancy 1-row-per-wave vectorized GEMV for M == 1 when N is moderate (N <= 8192):
// Launches 4x more blocks than the 4-row kernel to saturate all 56 CUs on RDNA4.
__global__ void matmul_w16a32_gemv_vec8_1row_kernel(
    const float* __restrict__  x,
    const __half* __restrict__ w,
    float* __restrict__        y,
    int32_t                    n,
    int32_t                    k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int waves   = blockDim.x >> 5;
    const int row     = blockIdx.x * waves + wave_id;
    if (row >= n) {
        return;
    }

    const int k8 = k >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint4*  w8 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * k);

    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const float4 xa = x4[i * 2];
        const float4 xb = x4[i * 2 + 1];
        const uint4  wp = w8[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&wp);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc))));
        acc = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))));
    }

    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// Fused M==1 FFN gate + up + SwiGLU GEMV:
// Shares X loads between w_gate and w_up, computes silu(gate) * up in registers.
__global__ void ffn_gate_up_swiglu_gemv_vec8_kernel(
    const float* __restrict__  x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ w_up,
    float* __restrict__        out,
    int32_t                    n,
    int32_t                    k
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= n) {
        return;
    }

    const int k8 = k >> 3;
    const float4* x4  = reinterpret_cast<const float4*>(x);
    const uint4*  wg8 = reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(row) * k);
    const uint4*  wu8 = reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(row) * k);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const float4 xa = x4[i * 2];
        const float4 xb = x4[i * 2 + 1];

        const uint4 pg = wg8[i];
        const __half2* hg = reinterpret_cast<const __half2*>(&pg);
        float2 g0 = __half22float2(hg[0]);
        float2 g1 = __half22float2(hg[1]);
        float2 g2 = __half22float2(hg[2]);
        float2 g3 = __half22float2(hg[3]);
        acc_g = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, acc_g))));
        acc_g = fmaf(g2.x, xb.x, fmaf(g2.y, xb.y, fmaf(g3.x, xb.z, fmaf(g3.y, xb.w, acc_g))));

        const uint4 pu = wu8[i];
        const __half2* hu = reinterpret_cast<const __half2*>(&pu);
        float2 u0 = __half22float2(hu[0]);
        float2 u1 = __half22float2(hu[1]);
        float2 u2 = __half22float2(hu[2]);
        float2 u3 = __half22float2(hu[3]);
        acc_u = fmaf(u0.x, xa.x, fmaf(u0.y, xa.y, fmaf(u1.x, xa.z, fmaf(u1.y, xa.w, acc_u))));
        acc_u = fmaf(u2.x, xb.x, fmaf(u2.y, xb.y, fmaf(u3.x, xb.z, fmaf(u3.y, xb.w, acc_u))));
    }

    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);
    if (lane == 0) {
        const float silu = acc_g / (1.0f + expf(-acc_g));
        out[row] = silu * acc_u;
    }
}

// LDS-tiled W16A32 GEMM for multi-token prefill (M > 1):
//   Y[M, N] = X[M, K] * W[N, K]^T
// Each 16x16 block computes a 64x64 output tile (4x4 per thread), loading W
// once from VRAM into LDS and reusing it across all 64 tokens in the tile.
constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kTileK = 16;

__global__ void matmul_w16a32_tiled_kernel(
    const float* __restrict__  x,
    const __half* __restrict__ w,
    float* __restrict__        y,
    int32_t                    m,
    int32_t                    n,
    int32_t                    k
) {
    __shared__ float s_x[kTileM][kTileK + 1];
    __shared__ float s_w[kTileN][kTileK + 1];

    const int tx = threadIdx.x; // 0..15 (along N)
    const int ty = threadIdx.y; // 0..15 (along M)
    const int tid = ty * 16 + tx; // 0..255

    const int block_m = blockIdx.y * kTileM;
    const int block_n = blockIdx.x * kTileN;

    float acc[4][4];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc[im][in] = 0.0f;
        }
    }

    // 256 threads load 64x16 = 1024 elements -> 4 elements per thread.
    const int load_row_base = tid >> 4; // 0..15
    const int load_col      = tid & 15; // 0..15

    for (int k0 = 0; k0 < k; k0 += kTileK) {
        const int gk = k0 + load_col;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = load_row_base + step * 16;
            const int gm = block_m + r;
            const int gn = block_n + r;
            s_x[r][load_col] = (gm < m && gk < k)
                ? x[static_cast<size_t>(gm) * k + gk]
                : 0.0f;
            s_w[r][load_col] = (gn < n && gk < k)
                ? __half2float(w[static_cast<size_t>(gn) * k + gk])
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTileK; ++kk) {
            float xv[4];
            float wv[4];
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                xv[im] = s_x[ty * 4 + im][kk];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                wv[in] = s_w[tx * 4 + in][kk];
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    acc[im][in] = fmaf(xv[im], wv[in], acc[im][in]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        const int gm = block_m + ty * 4 + im;
        if (gm < m) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int gn = block_n + tx * 4 + in;
                if (gn < n) {
                    y[static_cast<size_t>(gm) * n + gn] = acc[im][in];
                }
            }
        }
    }
}

__global__ void matmul_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__       y,
    int32_t                    m,
    int32_t                    n,
    int32_t                    k
) {
    const int lane     = threadIdx.x & (warpSize - 1);
    const int wave_id  = threadIdx.x / warpSize;
    const int out_n    = blockIdx.x * kWavesPerBlock + wave_id;
    const int tok_m    = blockIdx.y;

    if (out_n >= n || tok_m >= m) {
        return;
    }

    const __half* x_row = x + static_cast<size_t>(tok_m) * k;
    const __half* w_row = w + static_cast<size_t>(out_n) * k;

    float acc = 0.0f;
    for (int i = lane; i < k; i += warpSize) {
        acc += __half2float(x_row[i]) * __half2float(w_row[i]);
    }

    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(tok_m) * n + out_n] = __float2half(acc);
    }
}

// ============================================================================
// RDNA4 (gfx1200/gfx1201) WMMA GEMM: 64x128x32 block, 8 waves (256 threads)
//   - Each wave (32 lanes) computes a 32x32 output tile = 2x2 WMMA 16x16 tiles.
//   - X(f32) is cast to _Float16 on LDS load; W(f16) is loaded directly into LDS
//     using 128-bit vectorized loads when aligned.
//   - Accumulates in F32 via `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`.
// ============================================================================
typedef _Float16 fp16x8_t __attribute__((ext_vector_type(8)));
typedef float    fp32x8_t __attribute__((ext_vector_type(8)));

constexpr int kWmmaBM   = 64;
constexpr int kWmmaBN   = 128;
constexpr int kWmmaBK   = 64;
constexpr int kWmmaPadK = 72; // 64 + 8 padding to avoid LDS bank conflicts (8-elem aligned)

__global__ __launch_bounds__(256) void matmul_wmma_gfx12_kernel(
    const float* __restrict__     x,
    const _Float16* __restrict__  w,
    float* __restrict__           y,
    int32_t                       m,
    int32_t                       n,
    int32_t                       k
) {
    __shared__ _Float16 s_x[kWmmaBM][kWmmaPadK];
    __shared__ _Float16 s_w[kWmmaBN][kWmmaPadK];

    const int tid     = threadIdx.x;        // 0..255 (8 waves)
    const int wave_id = tid >> 5;           // 0..7
    const int lane    = tid & 31;           // 0..31
    const int idx16   = lane & 15;          // 0..15
    const int half16  = lane >> 4;          // 0..1

    const int wave_m  = wave_id >> 2;       // 0..1 (2 wave rows -> 64)
    const int wave_n  = wave_id & 3;        // 0..3 (4 wave cols -> 128)

    // L2-friendly block order: grid.x = M-tiles, grid.y = N-tiles so all M-tiles
    // for the same N-tile run concurrently and share W in L2 cache.
    const int block_m = blockIdx.x * kWmmaBM;
    const int block_n = blockIdx.y * kWmmaBN;

    fp32x8_t acc[2][2];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            acc[wm][wn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // 256 threads load:
    //   s_x: 64 x 64 = 4096 elems -> 2 chunks of 8 elems per thread
    //   s_w: 128 x 64 = 8192 elems -> 2 rows x 2 chunks of 8 elems per thread
    const int x_row  = tid >> 2;            // 0..63
    const int x_col0 = (tid & 3) << 3;      // 0, 8, 16, 24
    const int x_col1 = x_col0 + 32;         // 32, 40, 48, 56

    const int w_row0 = tid >> 2;            // 0..63
    const int w_row1 = w_row0 + 64;         // 64..127

    const int gm_load  = block_m + x_row;
    const int gn_load0 = block_n + w_row0;
    const int gn_load1 = block_n + w_row1;

    const bool aligned_k = ((k & 63) == 0);
    if (aligned_k) {
        for (int k0 = 0; k0 < k; k0 += kWmmaBK) {
            if (gm_load < m) {
                const float* xp0 = x + static_cast<size_t>(gm_load) * k + (k0 + x_col0);
                const float4 a0 = *reinterpret_cast<const float4*>(xp0);
                const float4 a1 = *reinterpret_cast<const float4*>(xp0 + 4);
                *reinterpret_cast<fp16x8_t*>(&s_x[x_row][x_col0]) = fp16x8_t{
                    static_cast<_Float16>(a0.x), static_cast<_Float16>(a0.y),
                    static_cast<_Float16>(a0.z), static_cast<_Float16>(a0.w),
                    static_cast<_Float16>(a1.x), static_cast<_Float16>(a1.y),
                    static_cast<_Float16>(a1.z), static_cast<_Float16>(a1.w)
                };
                const float* xp1 = x + static_cast<size_t>(gm_load) * k + (k0 + x_col1);
                const float4 b0 = *reinterpret_cast<const float4*>(xp1);
                const float4 b1 = *reinterpret_cast<const float4*>(xp1 + 4);
                *reinterpret_cast<fp16x8_t*>(&s_x[x_row][x_col1]) = fp16x8_t{
                    static_cast<_Float16>(b0.x), static_cast<_Float16>(b0.y),
                    static_cast<_Float16>(b0.z), static_cast<_Float16>(b0.w),
                    static_cast<_Float16>(b1.x), static_cast<_Float16>(b1.y),
                    static_cast<_Float16>(b1.z), static_cast<_Float16>(b1.w)
                };
            } else {
                *reinterpret_cast<uint4*>(&s_x[x_row][x_col0]) = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(&s_x[x_row][x_col1]) = uint4{0, 0, 0, 0};
            }
            *reinterpret_cast<uint4*>(&s_w[w_row0][x_col0]) = (gn_load0 < n)
                ? *reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn_load0) * k + (k0 + x_col0))
                : uint4{0, 0, 0, 0};
            *reinterpret_cast<uint4*>(&s_w[w_row0][x_col1]) = (gn_load0 < n)
                ? *reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn_load0) * k + (k0 + x_col1))
                : uint4{0, 0, 0, 0};
            *reinterpret_cast<uint4*>(&s_w[w_row1][x_col0]) = (gn_load1 < n)
                ? *reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn_load1) * k + (k0 + x_col0))
                : uint4{0, 0, 0, 0};
            *reinterpret_cast<uint4*>(&s_w[w_row1][x_col1]) = (gn_load1 < n)
                ? *reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn_load1) * k + (k0 + x_col1))
                : uint4{0, 0, 0, 0};

            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks * 16 + half16 * 8;
                fp16x8_t a_frag0 = *reinterpret_cast<const fp16x8_t*>(&s_x[wave_m * 32 + idx16][k_off]);
                fp16x8_t a_frag1 = *reinterpret_cast<const fp16x8_t*>(&s_x[wave_m * 32 + 16 + idx16][k_off]);
                fp16x8_t b_frag0 = *reinterpret_cast<const fp16x8_t*>(&s_w[wave_n * 32 + idx16][k_off]);
                fp16x8_t b_frag1 = *reinterpret_cast<const fp16x8_t*>(&s_w[wave_n * 32 + 16 + idx16][k_off]);
#if defined(__gfx1200__) || defined(__gfx1201__)
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag0, b_frag0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag0, b_frag1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag1, b_frag0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag1, b_frag1, acc[1][1]);
#else
                (void)a_frag0; (void)a_frag1; (void)b_frag0; (void)b_frag1;
#endif
            }

            __syncthreads();
        }
    } else {
    for (int k0 = 0; k0 < k; k0 += kWmmaBK) {
        auto load_x8 = [&](int col) {
            if (gm_load < m && (k0 + col + 8) <= k) {
                const float* xp = x + static_cast<size_t>(gm_load) * k + (k0 + col);
                const float4 v0 = *reinterpret_cast<const float4*>(xp);
                const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
                fp16x8_t h = {
                    static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                    static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                    static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                    static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
                };
                *reinterpret_cast<fp16x8_t*>(&s_x[x_row][col]) = h;
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gk = k0 + col + e;
                    s_x[x_row][col + e] = (gm_load < m && gk < k)
                        ? static_cast<_Float16>(x[static_cast<size_t>(gm_load) * k + gk])
                        : static_cast<_Float16>(0.0f);
                }
            }
        };
        load_x8(x_col0);
        load_x8(x_col1);

        auto load_w8 = [&](int r, int gn, int col) {
            if (gn < n && (k0 + col + 8) <= k) {
                *reinterpret_cast<uint4*>(&s_w[r][col]) =
                    *reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn) * k + (k0 + col));
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gk = k0 + col + e;
                    s_w[r][col + e] = (gn < n && gk < k)
                        ? w[static_cast<size_t>(gn) * k + gk]
                        : static_cast<_Float16>(0.0f);
                }
            }
        };
        load_w8(w_row0, gn_load0, x_col0);
        load_w8(w_row0, gn_load0, x_col1);
        load_w8(w_row1, gn_load1, x_col0);
        load_w8(w_row1, gn_load1, x_col1);

        __syncthreads();

        // Four K-steps of 16 each -> 2x2 WMMA per wave per step (16 WMMAs/wave/barrier)
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 16 + half16 * 8;
            fp16x8_t a_frag[2];
            fp16x8_t b_frag[2];
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r = wave_m * 32 + wm * 16 + idx16;
                a_frag[wm] = *reinterpret_cast<const fp16x8_t*>(&s_x[r][k_off]);
            }
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const int c = wave_n * 32 + wn * 16 + idx16;
                b_frag[wn] = *reinterpret_cast<const fp16x8_t*>(&s_w[c][k_off]);
            }
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        a_frag[wm], b_frag[wn], acc[wm][wn]
                    );
#else
                    (void)a_frag; (void)b_frag;
#endif
                }
            }
        }

        __syncthreads();
    }
    }

    // Store 2x2 16x16 output tiles: D[m = half16*8 + e, n = idx16]
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int base_m = block_m + wave_m * 32 + wm * 16 + half16 * 8;
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int gn = block_n + wave_n * 32 + wn * 16 + idx16;
            if (gn < n) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = base_m + e;
                    if (gm < m) {
                        y[static_cast<size_t>(gm) * n + gn] = acc[wm][wn][e];
                    }
                }
            }
        }
    }
}

// Fused multi-token FFN gate + up + SwiGLU WMMA (64x64x64, 8 waves, 18.4 KB LDS):
// Each wave computes 32x16 (2x1 WMMA) of both gate and up -> only 32 acc VGPRs -> high occupancy!
__global__ __launch_bounds__(256) void ffn_gate_up_swiglu_wmma_gfx12_kernel(
    const float* __restrict__    x,
    const _Float16* __restrict__ w_gate,
    const _Float16* __restrict__ w_up,
    float* __restrict__          out,
    int32_t                      m,
    int32_t                      n,
    int32_t                      k
) {
    __shared__ _Float16 s_x[64][72];
    __shared__ _Float16 s_w[64][72];

    const int tid     = threadIdx.x; // 0..255 (8 waves)
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int idx16   = lane & 15;
    const int half16  = lane >> 4;

    const int wave_m  = wave_id >> 2; // 0..1 -> 32 rows each (2x16)
    const int wave_n  = wave_id & 3;  // 0..3 -> 16 cols each (1x16)

    // L2-friendly block order: grid.x = M-tiles, grid.y = N-tiles
    const int block_m = blockIdx.x * 64;
    const int block_n = blockIdx.y * 64;

    fp32x8_t acc_g0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fp32x8_t acc_g1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fp32x8_t acc_u0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fp32x8_t acc_u1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // 256 threads load 64x64 = 4096 elems -> 2 chunks of 8 elems per thread
    const int row  = tid >> 2;        // 0..63
    const int col0 = (tid & 3) << 3;  // 0, 8, 16, 24
    const int col1 = col0 + 32;       // 32, 40, 48, 56

    const int gm = block_m + row;
    const int gn = block_n + row;

    for (int k0 = 0; k0 < k; k0 += 64) {
        if (gm < m) {
            const float* xp0 = x + static_cast<size_t>(gm) * k + (k0 + col0);
            const float4 a0 = *reinterpret_cast<const float4*>(xp0);
            const float4 a1 = *reinterpret_cast<const float4*>(xp0 + 4);
            *reinterpret_cast<fp16x8_t*>(&s_x[row][col0]) = fp16x8_t{
                static_cast<_Float16>(a0.x), static_cast<_Float16>(a0.y),
                static_cast<_Float16>(a0.z), static_cast<_Float16>(a0.w),
                static_cast<_Float16>(a1.x), static_cast<_Float16>(a1.y),
                static_cast<_Float16>(a1.z), static_cast<_Float16>(a1.w)
            };
            const float* xp1 = x + static_cast<size_t>(gm) * k + (k0 + col1);
            const float4 b0 = *reinterpret_cast<const float4*>(xp1);
            const float4 b1 = *reinterpret_cast<const float4*>(xp1 + 4);
            *reinterpret_cast<fp16x8_t*>(&s_x[row][col1]) = fp16x8_t{
                static_cast<_Float16>(b0.x), static_cast<_Float16>(b0.y),
                static_cast<_Float16>(b0.z), static_cast<_Float16>(b0.w),
                static_cast<_Float16>(b1.x), static_cast<_Float16>(b1.y),
                static_cast<_Float16>(b1.z), static_cast<_Float16>(b1.w)
            };
        } else {
            *reinterpret_cast<uint4*>(&s_x[row][col0]) = uint4{0, 0, 0, 0};
            *reinterpret_cast<uint4*>(&s_x[row][col1]) = uint4{0, 0, 0, 0};
        }

        // Pass 1: w_gate
        *reinterpret_cast<uint4*>(&s_w[row][col0]) = (gn < n) ? *reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(gn) * k + (k0 + col0)) : uint4{0, 0, 0, 0};
        *reinterpret_cast<uint4*>(&s_w[row][col1]) = (gn < n) ? *reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(gn) * k + (k0 + col1)) : uint4{0, 0, 0, 0};
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 16 + half16 * 8;
            fp16x8_t af0 = *reinterpret_cast<const fp16x8_t*>(&s_x[wave_m * 32 + idx16][k_off]);
            fp16x8_t af1 = *reinterpret_cast<const fp16x8_t*>(&s_x[wave_m * 32 + 16 + idx16][k_off]);
            fp16x8_t bf  = *reinterpret_cast<const fp16x8_t*>(&s_w[wave_n * 16 + idx16][k_off]);
#if defined(__gfx1200__) || defined(__gfx1201__)
            acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af0, bf, acc_g0);
            acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af1, bf, acc_g1);
#else
            (void)af0; (void)af1; (void)bf;
#endif
        }
        __syncthreads();

        // Pass 2: w_up (reusing s_x already in LDS)
        *reinterpret_cast<uint4*>(&s_w[row][col0]) = (gn < n) ? *reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(gn) * k + (k0 + col0)) : uint4{0, 0, 0, 0};
        *reinterpret_cast<uint4*>(&s_w[row][col1]) = (gn < n) ? *reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(gn) * k + (k0 + col1)) : uint4{0, 0, 0, 0};
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 16 + half16 * 8;
            fp16x8_t af0 = *reinterpret_cast<const fp16x8_t*>(&s_x[wave_m * 32 + idx16][k_off]);
            fp16x8_t af1 = *reinterpret_cast<const fp16x8_t*>(&s_x[wave_m * 32 + 16 + idx16][k_off]);
            fp16x8_t bf  = *reinterpret_cast<const fp16x8_t*>(&s_w[wave_n * 16 + idx16][k_off]);
#if defined(__gfx1200__) || defined(__gfx1201__)
            acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af0, bf, acc_u0);
            acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af1, bf, acc_u1);
#else
            (void)af0; (void)af1; (void)bf;
#endif
        }
        __syncthreads();
    }

    // Epilogue: silu(gate) * up
    const int out_n = block_n + wave_n * 16 + idx16;
    if (out_n < n) {
        const int base_m0 = block_m + wave_m * 32 + half16 * 8;
        const int base_m1 = base_m0 + 16;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int gm0 = base_m0 + e;
            if (gm0 < m) {
                const float g = acc_g0[e];
                const float u = acc_u0[e];
                out[static_cast<size_t>(gm0) * n + out_n] = (g / (1.0f + __expf(-g))) * u;
            }
            const int gm1 = base_m1 + e;
            if (gm1 < m) {
                const float g = acc_g1[e];
                const float u = acc_u1[e];
                out[static_cast<size_t>(gm1) * n + out_n] = (g / (1.0f + __expf(-g))) * u;
            }
        }
    }
}

inline int query_warp_size() {
    int dev = 0;
    hipDeviceProp_t prop;
    if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        return prop.warpSize;
    }
    return 32;
}

} // namespace

extern "C" {

int32_t my_hip_matmul_f32(
    const float* x,
    const float* w,
    float*       y,
    int32_t      m,
    int32_t      n,
    int32_t      k,
    void*        stream
) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int wave_size = query_warp_size();
    const dim3 block(kWavesPerBlock * wave_size);
    const dim3 grid((n + kWavesPerBlock - 1) / kWavesPerBlock, m);

    hipLaunchKernelGGL(
        matmul_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, w, y, m, n, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_w16a32(
    const float*    x,
    const uint16_t* w_f16,
    float*          y,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (m > 1) {
        const dim3 block(16, 16);
        const dim3 grid((n + kTileN - 1) / kTileN, (m + kTileM - 1) / kTileM);
        hipLaunchKernelGGL(
            matmul_w16a32_tiled_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            x, reinterpret_cast<const __half*>(w_f16), y, m, n, k
        );
    } else if ((k & 7) == 0 && query_warp_size() == 32) {
        if (n < 2048) {
            const int waves = (n <= 64) ? 1 : 4;
            const dim3 block(waves * 32);
            const dim3 grid((n + waves - 1) / waves);
            hipLaunchKernelGGL(
                matmul_w16a32_gemv_vec8_1row_kernel,
                grid, block, 0, static_cast<hipStream_t>(stream),
                x, reinterpret_cast<const __half*>(w_f16), y, n, k
            );
        } else if (n <= 8192) {
            const dim3 block(128);
            const dim3 grid((n + 7) / 8);
            hipLaunchKernelGGL(
                matmul_w16a32_gemv_vec8_2row_kernel,
                grid, block, 0, static_cast<hipStream_t>(stream),
                x, reinterpret_cast<const __half*>(w_f16), y, n, k
            );
        } else {
            constexpr int kRowsPerBlock = kGemvWavesPerBlock * kGemvRowsPerWave;
            const dim3 block(kGemvWavesPerBlock * 32);
            const dim3 grid((n + kRowsPerBlock - 1) / kRowsPerBlock);
            hipLaunchKernelGGL(
                matmul_w16a32_gemv_vec8_kernel,
                grid, block, 0, static_cast<hipStream_t>(stream),
                x, reinterpret_cast<const __half*>(w_f16), y, n, k
            );
        }
    } else {
        const int wave_size = query_warp_size();
        const dim3 block(kWavesPerBlock * wave_size);
        const dim3 grid((n + kWavesPerBlock - 1) / kWavesPerBlock, m);
        hipLaunchKernelGGL(
            matmul_w16a32_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            x, reinterpret_cast<const __half*>(w_f16), y, m, n, k
        );
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_f16(
    const uint16_t* x_f16,
    const uint16_t* w_f16,
    uint16_t*       y_f16,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int wave_size = query_warp_size();
    const dim3 block(kWavesPerBlock * wave_size);
    const dim3 grid((n + kWavesPerBlock - 1) / kWavesPerBlock, m);

    hipLaunchKernelGGL(
        matmul_f16_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const __half*>(x_f16),
        reinterpret_cast<const __half*>(w_f16),
        reinterpret_cast<__half*>(y_f16),
        m, n, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

// ============================================================================
// High-Throughput Double-Buffered 128x128x32 RDNA4 WMMA GEMM (F16 x F16 -> F32)
//   - Pre-cast X(f32)->X(f16) once per projection; zero conversion inside GEMM.
//   - 8 waves/WG (256 threads), 2x4 wave layout -> 4x2 WMMA-16 tiles/wave (16 WMMAs/K=32).
//   - Register-prefetched double-buffered LDS (1 __syncthreads() per K=32).
//   - L2 tile swizzle (GROUP_M = 8) for Infinity Cache reuse.
// ============================================================================

__global__ __launch_bounds__(256) void f32_to_f16_vec4_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__    dst,
    int64_t                   n_elems
) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = idx4 * 4;
    if (base + 3 < n_elems) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 out;
        __builtin_memcpy(&out.x, &h0, 4);
        __builtin_memcpy(&out.y, &h1, 4);
        *reinterpret_cast<uint2*>(dst + base) = out;
    } else {
        for (int64_t i = base; i < n_elems && i < base + 4; ++i) {
            __half h = __float2half(src[i]);
            uint16_t bits;
            __builtin_memcpy(&bits, &h, 2);
            dst[i] = bits;
        }
    }
}

} // extern "C"

namespace {

// ============================================================================
// Prompt GEMM for RDNA4: X(f16) * W(f16)^T -> Y, K in steps of 64.
//   - A workgroup (8 waves) owns BM x 128 outputs, BM = 64 * WTM. Each wave
//     keeps WTM x 4 WMMA tiles in registers.
//   - The next K step is requested from VRAM before the current one is
//     multiplied, so no wave waits a full memory round trip per step.
//   - Barriers are split: a wave signals once it has read the last LDS
//     fragments, multiplies them, and only then waits for the others.
//   - Rows past M or N read a clamped valid row. Their products are never
//     stored, so the load path needs no branches and no zero fill.
//   - K steps go into every output in ascending order, 16 at a time. That order
//     decides the bits, so results do not depend on the tile shape.
// ============================================================================

template <int WTM>
__global__ __launch_bounds__(256, 2) void prompt_gemm_f16_kernel(
    const _Float16* __restrict__ x,
    const _Float16* __restrict__ w,
    float* __restrict__          y,
    int32_t                      m,
    int32_t                      n,
    int32_t                      k,
    int32_t                      num_m_tiles,
    int32_t                      num_n_tiles,
    int32_t                      group_m
) {
    constexpr int BM  = 64 * WTM;
    constexpr int BN  = 128;
    constexpr int BK  = 64;
    constexpr int ROW = BK + 8;    // 144 B stride avoids LDS bank conflicts
    constexpr int XP  = BM / 32;   // 16-byte loads per thread and K step
    constexpr int WP  = BN / 32;

    // Tiles are visited in groups of `group_m` M-tiles: a group sweeps all of W
    // while its rows of X stay in cache.
    const int bid = static_cast<int>(blockIdx.x);
    const int gid = bid / (group_m * num_n_tiles);
    const int fm  = gid * group_m;
    const int gm  = min(group_m, num_m_tiles - fm);
    const int ig  = bid - fm * num_n_tiles;
    const int block_m = (fm + ig % gm) * BM;
    const int block_n = (ig / gm) * BN;
    const int m_rows  = min(BM, m - block_m);
    const int n_rows  = min(BN, n - block_n);

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;
    const int wave_m  = (wave_id >> 1) * (WTM * 16);
    const int wave_n  = (wave_id & 1) * 64;
    const int idx16   = lane & 15;
    const int half16  = lane >> 4;

    __shared__ _Float16 s_a[BM][ROW];
    __shared__ _Float16 s_b[BN][ROW];

    const int l_col = (tid & 7) * 8;
    const int l_row = tid >> 3;

    // 32-bit byte offsets from the tile base keep addresses in one VGPR each.
    const uint32_t row_bytes = static_cast<uint32_t>(k) * 2u;
    const char* x_tile = reinterpret_cast<const char*>(x) + static_cast<size_t>(block_m) * row_bytes;
    const char* w_tile = reinterpret_cast<const char*>(w) + static_cast<size_t>(block_n) * row_bytes;
    uint32_t xo[XP], wo[WP];
    #pragma unroll
    for (int p = 0; p < XP; ++p) {
        xo[p] = static_cast<uint32_t>(min(l_row + p * 32, m_rows - 1)) * row_bytes + l_col * 2;
    }
    #pragma unroll
    for (int p = 0; p < WP; ++p) {
        wo[p] = static_cast<uint32_t>(min(l_row + p * 32, n_rows - 1)) * row_bytes + l_col * 2;
    }

    // Waves whose rows or columns are all past the edge only help with loading.
    const bool live = wave_m < m_rows && wave_n < n_rows;

    wmma::F32x8 acc[WTM][4];
    #pragma unroll
    for (int i = 0; i < WTM; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = wmma::F32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    wmma::U32x4 pa[XP], pb[WP];
    auto fetch = [&](int k0) {
        const char* xk = x_tile + static_cast<size_t>(k0) * 2;
        const char* wk = w_tile + static_cast<size_t>(k0) * 2;
        #pragma unroll
        for (int p = 0; p < WP; ++p) pb[p] = *reinterpret_cast<const wmma::U32x4*>(wk + wmma::opaque(wo[p]));
        #pragma unroll
        for (int p = 0; p < XP; ++p) pa[p] = *reinterpret_cast<const wmma::U32x4*>(xk + wmma::opaque(xo[p]));
    };
    auto stage = [&]() {
        #pragma unroll
        for (int p = 0; p < WP; ++p) *reinterpret_cast<wmma::U32x4*>(&s_b[l_row + p * 32][l_col]) = pb[p];
        #pragma unroll
        for (int p = 0; p < XP; ++p) *reinterpret_cast<wmma::U32x4*>(&s_a[l_row + p * 32][l_col]) = pa[p];
    };
    wmma::F16x8 af[WTM], bf[4];
    auto read_frags = [&](int ks) {
        const int koff = ks * 16 + half16 * 8;
        #pragma unroll
        for (int i = 0; i < WTM; ++i) af[i] = *reinterpret_cast<const wmma::F16x8*>(&s_a[wave_m + i * 16 + idx16][koff]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = *reinterpret_cast<const wmma::F16x8*>(&s_b[wave_n + j * 16 + idx16][koff]);
    };
    auto multiply = [&]() {
        #pragma unroll
        for (int i = 0; i < WTM; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = wmma::step_f16(af[i], bf[j], acc[i][j]);
        }
    };

    fetch(0);
    for (int k0 = 0; k0 < k; k0 += BK) {
        stage();
        wmma::barrier_arrive();
        const int next = k0 + BK;
        if (next < k) fetch(next);
        wmma::barrier_wait();
        if (live) {
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                read_frags(ks);
                multiply();
            }
            read_frags(3);
        }
        wmma::barrier_arrive();
        if (live) multiply();
        wmma::barrier_wait();
    }

    if (!live) return;
    float* y_tile = y + static_cast<size_t>(block_m + wave_m + half16 * 8) * n + (block_n + wave_n + idx16);
    const int m_left = m_rows - wave_m - half16 * 8;
    const int n_left = n_rows - wave_n - idx16;
    #pragma unroll
    for (int i = 0; i < WTM; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int dm = i * 16 + e;
            if (dm >= m_left) continue;
            float* row = y_tile + static_cast<size_t>(dm) * n;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j * 16 < n_left) row[j * 16] = acc[i][j][e];
            }
        }
    }
}

} // namespace

extern "C" {

int32_t my_hip_f32_to_f16(
    const float* src,
    uint16_t*    dst_f16,
    int64_t      n_elems,
    void*        stream
) {
    if (n_elems <= 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int64_t n4 = (n_elems + 3) / 4;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((n4 + 255) / 256));
    hipLaunchKernelGGL(
        f32_to_f16_vec4_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        src, dst_f16, n_elems
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_wmma_f16_f32(
    const uint16_t* x_f16,
    const uint16_t* w_f16,
    float*          y,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
) {
    if (m <= 0 || n <= 0 || k <= 0 || (k & 63) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    // Each group sweeps all of W once. 16 MB of X per group stays in the
    // last-level cache next to the part of W in use.
    const int64_t x_row_bytes = static_cast<int64_t>(k) * 2;
    const int32_t bm      = (m > 128) ? 256 : 128;
    const int32_t num_m   = (m + bm - 1) / bm;
    const int32_t num_n   = (n + 127) / 128;
    const int64_t fit     = (16LL << 20) / (x_row_bytes * bm);
    const int32_t group_m = static_cast<int32_t>(fit < 1 ? 1 : (fit > num_m ? num_m : fit));
    const dim3 grid(static_cast<unsigned int>(num_m) * static_cast<unsigned int>(num_n));
    const _Float16* x = reinterpret_cast<const _Float16*>(x_f16);
    const _Float16* w = reinterpret_cast<const _Float16*>(w_f16);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (bm == 256) {
        hipLaunchKernelGGL(prompt_gemm_f16_kernel<4>, grid, dim3(256), 0, s, x, w, y, m, n, k, num_m, num_n, group_m);
    } else {
        hipLaunchKernelGGL(prompt_gemm_f16_kernel<2>, grid, dim3(256), 0, s, x, w, y, m, n, k, num_m, num_n, group_m);
    }
    return static_cast<int32_t>(hipGetLastError());
}

// ============================================================================
// RDNA4 (gfx1200/gfx1201) IU8 WMMA GEMM: 128x64x128, Per-256-Block Scales
//   - `v_wmma_i32_16x16x16_iu8` runs at 8 cycles/inst (2x FP16 WMMA throughput)
//     and halves activation/weight memory & LDS traffic.
//   - Accumulates exact int32 over 2x BK=128 steps (256 elems), then flushes
//     into F32 using per-256-block scales loaded via LDS (zero extra barriers).
// ============================================================================
typedef int8_t  i8x8_t  __attribute__((ext_vector_type(8)));
typedef int32_t i32x8_t __attribute__((ext_vector_type(8)));

__global__ __launch_bounds__(256, 4) void quantize_f16_to_i8_blk256_kernel(
    const uint16_t* __restrict__ src_f16,
    int8_t* __restrict__         dst_i8,
    float* __restrict__          dst_scales,
    int64_t                      n_blocks
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int64_t ib  = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (ib >= n_blocks) return;

    const uint4 raw = reinterpret_cast<const uint4*>(src_f16)[static_cast<size_t>(ib) * 32 + lane];
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    float2 f0 = __half22float2(h2[0]);
    float2 f1 = __half22float2(h2[1]);
    float2 f2 = __half22float2(h2[2]);
    float2 f3 = __half22float2(h2[3]);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))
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
    p8[0] = static_cast<int8_t>(__float2int_rn(f0.x * inv_s));
    p8[1] = static_cast<int8_t>(__float2int_rn(f0.y * inv_s));
    p8[2] = static_cast<int8_t>(__float2int_rn(f1.x * inv_s));
    p8[3] = static_cast<int8_t>(__float2int_rn(f1.y * inv_s));
    p8[4] = static_cast<int8_t>(__float2int_rn(f2.x * inv_s));
    p8[5] = static_cast<int8_t>(__float2int_rn(f2.y * inv_s));
    p8[6] = static_cast<int8_t>(__float2int_rn(f3.x * inv_s));
    p8[7] = static_cast<int8_t>(__float2int_rn(f3.y * inv_s));

    reinterpret_cast<uint2*>(dst_i8)[static_cast<size_t>(ib) * 32 + lane] = pk;
    if (lane == 0) {
        dst_scales[ib] = scale;
    }
}

__global__ __launch_bounds__(256, 2) void matmul_wmma_i8_blk256_f32_128x64_gfx12_kernel(
    const int8_t* __restrict__ x,
    const float* __restrict__  sx,
    const int8_t* __restrict__ w,
    const float* __restrict__  sw,
    float* __restrict__        y,
    int32_t                    m,
    int32_t                    n,
    int32_t                    k,
    int32_t                    num_m_tiles,
    int32_t                    num_n_tiles,
    int32_t                    group_m_max
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr int PAD = 16; // 144 B stride: 16-byte aligned for uint4 LDS stores

    const int bid = static_cast<int>(blockIdx.x);
    int tile_m, tile_n;
    if (group_m_max >= num_m_tiles) {
        tile_m = bid % num_m_tiles;
        tile_n = bid / num_m_tiles;
    } else {
        const int tpg = group_m_max * num_n_tiles;
        const int gid = bid / tpg;
        const int fm  = gid * group_m_max;
        const int gm  = min(group_m_max, num_m_tiles - fm);
        const int ig  = bid - gid * tpg;
        tile_m = fm + (ig % gm);
        tile_n = ig / gm;
    }

    const int block_m = tile_m * BM;
    const int block_n = tile_n * BN;

    const int tid     = threadIdx.x; // 0..255
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;    // 0..7
    const int wm_id   = wave_id >> 1; // 0..3 (32 rows/wave = 2 WMMA-16)
    const int wn_id   = wave_id & 1;  // 0..1 (32 cols/wave = 2 WMMA-16)
    const int idx16   = lane & 15;
    const int half16  = lane >> 4;

    __shared__ int8_t s_a[BM][BK + PAD]; // 18 KB
    __shared__ int8_t s_b[BN][BK + PAD]; //  9 KB
    __shared__ float  s_sx[BM];          // 512 B
    __shared__ float  s_sw[BN];          // 256 B (total 27.75 KB -> 2 WG/WGP!)

    const int l_col = (tid & 7) * 16; // 0, 16, ..., 112
    const int l_r0  = tid >> 3;       // 0..31

    const int8_t* xp[4];
    const int8_t* wp[2];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = l_r0 + p * 32;
        xp[p] = (block_m + r < m) ? (x + static_cast<size_t>(block_m + r) * k + l_col) : nullptr;
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = l_r0 + p * 32;
        wp[p] = (block_n + r < n) ? (w + static_cast<size_t>(block_n + r) * k + l_col) : nullptr;
    }

    const int n_blk = k >> 8;
    const float* sx_ptr = (tid < BM && block_m + tid < m)
        ? (sx + static_cast<size_t>(block_m + tid) * n_blk) : nullptr;
    const float* sw_ptr = (tid >= 128 && (tid - 128) < BN && block_n + (tid - 128) < n)
        ? (sw + static_cast<size_t>(block_n + (tid - 128)) * n_blk) : nullptr;

    fp32x8_t facc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            facc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Prologue: load K-tile 0 (blk=0, k_half=0) and blk=0 scales into LDS
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = l_r0 + p * 32;
        *reinterpret_cast<uint4*>(&s_a[r][l_col]) = xp[p] ? *reinterpret_cast<const uint4*>(xp[p]) : uint4{0, 0, 0, 0};
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = l_r0 + p * 32;
        *reinterpret_cast<uint4*>(&s_b[r][l_col]) = wp[p] ? *reinterpret_cast<const uint4*>(wp[p]) : uint4{0, 0, 0, 0};
    }
    if (tid < BM) {
        s_sx[tid] = sx_ptr ? sx_ptr[0] : 0.0f;
    } else if (tid < 128 + BN) {
        s_sw[tid - 128] = sw_ptr ? sw_ptr[0] : 0.0f;
    }
    LDS_BARRIER();

    auto run_bk128 = [&](i32x8_t (&iacc)[2][2], int nk, bool has_next, uint4 (&pa)[4], uint4 (&pb)[2]) {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (has_next && (ks & 1) == 0) {
                const int p = ks >> 1;
                pa[p] = xp[p] ? *reinterpret_cast<const uint4*>(xp[p] + nk) : uint4{0, 0, 0, 0};
                if (p < 2) {
                    pb[p] = wp[p] ? *reinterpret_cast<const uint4*>(wp[p] + nk) : uint4{0, 0, 0, 0};
                }
            }
            const int koff = ks * 16 + half16 * 8;
            const i8x8_t af0 = *reinterpret_cast<const i8x8_t*>(&s_a[wm_id * 32 + idx16][koff]);
            const i8x8_t af1 = *reinterpret_cast<const i8x8_t*>(&s_a[wm_id * 32 + 16 + idx16][koff]);
            const i8x8_t bf0 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 32 + idx16][koff]);
            const i8x8_t bf1 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 32 + 16 + idx16][koff]);
#if defined(__gfx1200__) || defined(__gfx1201__)
            iacc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf0, iacc[0][0], false);
            iacc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf1, iacc[0][1], false);
            iacc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf0, iacc[1][0], false);
            iacc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf1, iacc[1][1], false);
#else
            (void)af0; (void)af1; (void)bf0; (void)bf1; (void)iacc;
#endif
        }
    };

    for (int blk = 0; blk < n_blk; ++blk) {
        i32x8_t iacc[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                iacc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        uint4 pa[4], pb[2];
        const int k0 = blk * 256;

        // First half: [k0, k0 + 128), prefetch [k0 + 128, k0 + 256)
        run_bk128(iacc, k0 + 128, true, pa, pb);
        LDS_BARRIER();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = l_r0 + p * 32;
            *reinterpret_cast<uint4*>(&s_a[r][l_col]) = pa[p];
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = l_r0 + p * 32;
            *reinterpret_cast<uint4*>(&s_b[r][l_col]) = pb[p];
        }
        LDS_BARRIER();

        // Second half: [k0 + 128, k0 + 256), prefetch next blk's first half
        const bool has_next = (blk + 1 < n_blk);
        run_bk128(iacc, k0 + 256, has_next, pa, pb);

        // Flush exact int32 block sum into F32 accumulator using s_sx and s_sw
        float sw_v[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            sw_v[j] = s_sw[wn_id * 32 + j * 16 + idx16];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int m_base = wm_id * 32 + i * 16 + half16 * 8;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx_v = s_sx[m_base + e];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    facc[i][j][e] = fmaf(static_cast<float>(iacc[i][j][e]), sx_v * sw_v[j], facc[i][j][e]);
                }
            }
        }

        if (has_next) {
            LDS_BARRIER();
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = l_r0 + p * 32;
                *reinterpret_cast<uint4*>(&s_a[r][l_col]) = pa[p];
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = l_r0 + p * 32;
                *reinterpret_cast<uint4*>(&s_b[r][l_col]) = pb[p];
            }
            if (tid < BM) {
                s_sx[tid] = sx_ptr ? sx_ptr[blk + 1] : 0.0f;
            } else if (tid < 128 + BN) {
                s_sw[tid - 128] = sw_ptr ? sw_ptr[blk + 1] : 0.0f;
            }
            LDS_BARRIER();
        }
    }

    // Store 2x2 16x16 output tiles
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int bm = block_m + wm_id * 32 + i * 16 + half16 * 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int gn = block_n + wn_id * 32 + j * 16 + idx16;
            if (gn < n) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = bm + e;
                    if (gm < m) {
                        y[static_cast<size_t>(gm) * n + gn] = facc[i][j][e];
                    }
                }
            }
        }
    }
}

int32_t my_hip_quantize_f16_to_i8_blk256(
    const uint16_t* src_f16,
    int8_t*         dst_i8,
    float*          dst_scales,
    int64_t         n_elems,
    void*           stream
) {
    if (n_elems <= 0 || (n_elems & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int64_t n_blocks = n_elems >> 8;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((n_blocks + 7) / 8));
    hipLaunchKernelGGL(
        quantize_f16_to_i8_blk256_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        src_f16, dst_i8, dst_scales, n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

// 0-spill 128x128x128 per-256-block IU8 WMMA (2x4 tiles/wave, 212 VGPRs, 0 spill, ~174 TOPS).
__global__ __launch_bounds__(256, 1) void matmul_wmma_i8_blk256_f32_128x128_gfx12_kernel(
    const int8_t* __restrict__ x,
    const float* __restrict__  sx,
    const int8_t* __restrict__ w,
    const float* __restrict__  sw,
    float* __restrict__        y,
    int32_t                    m,
    int32_t                    n,
    int32_t                    k,
    int32_t                    num_m_tiles,
    int32_t                    num_n_tiles,
    int32_t                    group_m_max
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int PAD = 16;

    const int bid = static_cast<int>(blockIdx.x);
    int tile_m, tile_n;
    if (group_m_max >= num_m_tiles) {
        tile_m = bid % num_m_tiles;
        tile_n = bid / num_m_tiles;
    } else {
        const int tpg = group_m_max * num_n_tiles;
        const int gid = bid / tpg;
        const int fm  = gid * group_m_max;
        const int gm  = min(group_m_max, num_m_tiles - fm);
        const int ig  = bid - gid * tpg;
        tile_m = fm + (ig % gm);
        tile_n = ig / gm;
    }

    const int block_m = tile_m * BM;
    const int block_n = tile_n * BN;

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;
    const int wm_id   = wave_id >> 1;
    const int wn_id   = wave_id & 1;
    const int idx16   = lane & 15;
    const int half16  = lane >> 4;

    __shared__ int8_t s_a[BM][BK + PAD];
    __shared__ int8_t s_b[BN][BK + PAD];
    __shared__ float  s_sx[BM];
    __shared__ float  s_sw[BN];

    const int l_col = (tid & 7) * 16;
    const int l_r0  = tid >> 3;
    const int n_blk = k >> 8;

    const int8_t* xp[4];
    const int8_t* wp[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = l_r0 + p * 32;
        xp[p] = (block_m + r < m) ? (x + static_cast<size_t>(block_m + r) * k + l_col) : nullptr;
        wp[p] = (block_n + r < n) ? (w + static_cast<size_t>(block_n + r) * k + l_col) : nullptr;
    }
    const float* sx_ptr = (tid < 128 && block_m + tid < m)
        ? (sx + static_cast<size_t>(block_m + tid) * n_blk) : nullptr;
    const float* sw_ptr = (tid >= 128 && block_n + (tid - 128) < n)
        ? (sw + static_cast<size_t>(block_n + (tid - 128)) * n_blk) : nullptr;

    fp32x8_t facc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            facc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = l_r0 + p * 32;
        *reinterpret_cast<uint4*>(&s_a[r][l_col]) = xp[p] ? *reinterpret_cast<const uint4*>(xp[p]) : uint4{0, 0, 0, 0};
        *reinterpret_cast<uint4*>(&s_b[r][l_col]) = wp[p] ? *reinterpret_cast<const uint4*>(wp[p]) : uint4{0, 0, 0, 0};
    }
    if (tid < 128) {
        s_sx[tid] = sx_ptr ? sx_ptr[0] : 0.0f;
    } else {
        s_sw[tid - 128] = sw_ptr ? sw_ptr[0] : 0.0f;
    }
    LDS_BARRIER();

    for (int blk = 0; blk < n_blk; ++blk) {
        i32x8_t iacc[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                iacc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        uint4 pa[4], pb[4];
        const int k0 = blk * 256;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            pa[p] = xp[p] ? *reinterpret_cast<const uint4*>(xp[p] + k0 + 128) : uint4{0, 0, 0, 0};
            pb[p] = wp[p] ? *reinterpret_cast<const uint4*>(wp[p] + k0 + 128) : uint4{0, 0, 0, 0};
        }
        #pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
            const int koff = ks * 16 + half16 * 8;
            const i8x8_t af0 = *reinterpret_cast<const i8x8_t*>(&s_a[wm_id * 32 + idx16][koff]);
            const i8x8_t af1 = *reinterpret_cast<const i8x8_t*>(&s_a[wm_id * 32 + 16 + idx16][koff]);
            const i8x8_t bf0 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 64 + idx16][koff]);
            const i8x8_t bf1 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 64 + 16 + idx16][koff]);
            const i8x8_t bf2 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 64 + 32 + idx16][koff]);
            const i8x8_t bf3 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 64 + 48 + idx16][koff]);
#if defined(__gfx1200__) || defined(__gfx1201__)
            iacc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf0, iacc[0][0], false);
            iacc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf1, iacc[0][1], false);
            iacc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf2, iacc[0][2], false);
            iacc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf3, iacc[0][3], false);
            iacc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf0, iacc[1][0], false);
            iacc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf1, iacc[1][1], false);
            iacc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf2, iacc[1][2], false);
            iacc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf3, iacc[1][3], false);
#else
            (void)af0; (void)af1; (void)bf0; (void)bf1; (void)bf2; (void)bf3;
#endif
        }
        LDS_BARRIER();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = l_r0 + p * 32;
            *reinterpret_cast<uint4*>(&s_a[r][l_col]) = pa[p];
            *reinterpret_cast<uint4*>(&s_b[r][l_col]) = pb[p];
        }
        LDS_BARRIER();

        const bool has_next = (blk + 1 < n_blk);
        if (has_next) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                pa[p] = xp[p] ? *reinterpret_cast<const uint4*>(xp[p] + k0 + 256) : uint4{0, 0, 0, 0};
                pb[p] = wp[p] ? *reinterpret_cast<const uint4*>(wp[p] + k0 + 256) : uint4{0, 0, 0, 0};
            }
        }
        #pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
            const int koff = ks * 16 + half16 * 8;
            const i8x8_t af0 = *reinterpret_cast<const i8x8_t*>(&s_a[wm_id * 32 + idx16][koff]);
            const i8x8_t af1 = *reinterpret_cast<const i8x8_t*>(&s_a[wm_id * 32 + 16 + idx16][koff]);
            const i8x8_t bf0 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 64 + idx16][koff]);
            const i8x8_t bf1 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 64 + 16 + idx16][koff]);
            const i8x8_t bf2 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 64 + 32 + idx16][koff]);
            const i8x8_t bf3 = *reinterpret_cast<const i8x8_t*>(&s_b[wn_id * 64 + 48 + idx16][koff]);
#if defined(__gfx1200__) || defined(__gfx1201__)
            iacc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf0, iacc[0][0], false);
            iacc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf1, iacc[0][1], false);
            iacc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf2, iacc[0][2], false);
            iacc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf3, iacc[0][3], false);
            iacc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf0, iacc[1][0], false);
            iacc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf1, iacc[1][1], false);
            iacc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf2, iacc[1][2], false);
            iacc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf3, iacc[1][3], false);
#else
            (void)af0; (void)af1; (void)bf0; (void)bf1; (void)bf2; (void)bf3;
#endif
        }

        float sw_v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) sw_v[j] = s_sw[wn_id * 64 + j * 16 + idx16];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int m_base = wm_id * 32 + i * 16 + half16 * 8;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx_v = s_sx[m_base + e];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    facc[i][j][e] = fmaf(static_cast<float>(iacc[i][j][e]), sx_v * sw_v[j], facc[i][j][e]);
                }
            }
        }

        if (has_next) {
            LDS_BARRIER();
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = l_r0 + p * 32;
                *reinterpret_cast<uint4*>(&s_a[r][l_col]) = pa[p];
                *reinterpret_cast<uint4*>(&s_b[r][l_col]) = pb[p];
            }
            if (tid < 128) {
                s_sx[tid] = sx_ptr ? sx_ptr[blk + 1] : 0.0f;
            } else {
                s_sw[tid - 128] = sw_ptr ? sw_ptr[blk + 1] : 0.0f;
            }
            LDS_BARRIER();
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int bm = block_m + wm_id * 32 + i * 16 + half16 * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = block_n + wn_id * 64 + j * 16 + idx16;
            if (gn < n) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = bm + e;
                    if (gm < m) {
                        y[static_cast<size_t>(gm) * n + gn] = facc[i][j][e];
                    }
                }
            }
        }
    }
}

int32_t my_hip_matmul_wmma_i8_blk256_f32(
    const int8_t* x_i8,
    const float*  x_scales,
    const int8_t* w_i8,
    const float*  w_scales,
    float*        y,
    int32_t       m,
    int32_t       n,
    int32_t       k,
    void*         stream
) {
    if (m <= 0 || n <= 0 || k <= 0 || (k & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int32_t num_m = (m + 127) / 128;
    const size_t x_bytes = static_cast<size_t>(m) * static_cast<size_t>(k);
    const int32_t group_m_max = (x_bytes > 48u * 1024u * 1024u) ? 8 : num_m;
    if (m >= 1024 && n >= 2048) {
        const int32_t num_n = (n + 127) / 128;
        hipLaunchKernelGGL(
            matmul_wmma_i8_blk256_f32_128x128_gfx12_kernel,
            dim3(num_m * num_n), dim3(256), 0, static_cast<hipStream_t>(stream),
            x_i8, x_scales, w_i8, w_scales, y, m, n, k, num_m, num_n, group_m_max
        );
    } else {
        const int32_t num_n = (n + 63) / 64;
        hipLaunchKernelGGL(
            matmul_wmma_i8_blk256_f32_128x64_gfx12_kernel,
            dim3(num_m * num_n), dim3(256), 0, static_cast<hipStream_t>(stream),
            x_i8, x_scales, w_i8, w_scales, y, m, n, k, num_m, num_n, group_m_max
        );
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_matmul_wmma(
    const float*    x,
    const uint16_t* w_f16,
    float*          y,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
#if defined(__HIP_PLATFORM_AMD__)
    // Launch RDNA4 gfx12 WMMA 64x128x64 kernel (grid.x = M-tiles, grid.y = N-tiles for L2 reuse of W).
    const dim3 block(256);
    const dim3 grid((m + 64 - 1) / 64, (n + 128 - 1) / 128);
    hipLaunchKernelGGL(
        matmul_wmma_gfx12_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, reinterpret_cast<const _Float16*>(w_f16), y, m, n, k
    );
    return static_cast<int32_t>(hipGetLastError());
#else
    return my_hip_matmul_w16a32(x, w_f16, y, m, n, k, stream);
#endif
}

int32_t my_hip_ffn_gate_up_swiglu_gemv_w16a32(
    const float*    x,
    const uint16_t* w_gate_f16,
    const uint16_t* w_up_f16,
    float*          out,
    int32_t         n,
    int32_t         k,
    void*           stream
) {
    if (n <= 0 || k <= 0 || (k & 7) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid((n + 3) / 4);
    hipLaunchKernelGGL(
        ffn_gate_up_swiglu_gemv_vec8_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x,
        reinterpret_cast<const __half*>(w_gate_f16),
        reinterpret_cast<const __half*>(w_up_f16),
        out, n, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_ffn_gate_up_swiglu_wmma(
    const float*    x,
    const uint16_t* w_gate_f16,
    const uint16_t* w_up_f16,
    float*          out,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((m + 63) / 64, (n + 63) / 64);
    hipLaunchKernelGGL(
        ffn_gate_up_swiglu_wmma_gfx12_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x,
        reinterpret_cast<const _Float16*>(w_gate_f16),
        reinterpret_cast<const _Float16*>(w_up_f16),
        out, m, n, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
