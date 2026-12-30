// Routed experts of a Nano prompt chunk, many experts per launch.
//
// One batch holds up to a few experts and all tokens that picked them. An
// "item" is one (expert, token) pair; items are numbered expert by expert.
//   1. decode the experts' up weights to int8 (one scale per 256 weights)
//   2. up product + activation + int8 output, without a float copy in VRAM
//   3. decode the down weights
//   4. down product
//   5. add each token's items to its output row, in expert order
// Every step gives the same bits as running the experts one after another
// through dequantize_row_i8_blk256, matmul_wmma_i8_blk256_f32, nano_relu_sqr,
// quantize_f32_to_i8_blk256 and scatter_add.

#include "kernels.h"
#include "nano_wave.h"
#include "wmma_common.h"

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

using wmma::lds_barrier;
using nano_wave::swap16f;
using nano_wave::swap_by8f;
using sb32::swap8f;

// Same formula as nano_relu_sqr in nano.hip.
__device__ __forceinline__ float prompt_relu_sqr(float x) {
    const float y = 16.0f * tanhf(x * 0.0625f);
    const float r = y > 0.0f ? y : 0.0f;
    return r * r;
}

__device__ __forceinline__ uint32_t quant_byte(float v, float inv_s) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v * inv_s))));
}

// ---------------------------------------------------------------------------
// Weights -> int8. A lane decodes 32 weights, so a wave has four 256-weight
// blocks in flight, and a workgroup fills its lookup table once for
// kSteps * 32 blocks.
// ---------------------------------------------------------------------------
constexpr int kDecodeSteps  = 8;
constexpr int kDecodeBlocks = 32 * kDecodeSteps;

template <int QT>
__global__ __launch_bounds__(256) void prompt_decode_i8_kernel(
    const uint64_t* __restrict__ experts, // address of each expert
    int64_t                      offset,  // of the wanted matrix inside an expert
    int8_t* __restrict__         dst,
    float* __restrict__          dst_scales,
    int32_t                      n_experts,
    int32_t                      blocks_per_expert
) {
    __shared__ uint64_t lut[(sb32::lut_bytes(QT) + 7) / 8];
    sb32::fill_lut(QT, lut);
    lds_barrier();

    const int tid = threadIdx.x;
    const int sub = tid & 7;
    const int i0  = tid >> 3; // block of this lane within a step
    const int groups = (blocks_per_expert + kDecodeBlocks - 1) / kDecodeBlocks;
    const int e = static_cast<int>(blockIdx.x) / groups;
    const int first = (static_cast<int>(blockIdx.x) % groups) * kDecodeBlocks;
    if (e >= n_experts) return;
    const uint8_t* src = wmma::vram_ptr(experts[e]) + offset;
    const size_t out0 = static_cast<size_t>(e) * blocks_per_expert;

    #pragma unroll 1
    for (int s = 0; s < kDecodeSteps; ++s) {
        const int ib = first + s * 32 + i0;
        if (ib >= blocks_per_expert) break;
        const sb32::Weights32 r = sb32::decode<QT>(
            src + static_cast<size_t>(ib) * sb32::block_bytes(QT), sub, lut);
        const float unit = r.d * sb32::scale_unit(QT);
        const float s0 = unit * static_cast<float>(r.l0);
        const float s1 = sb32::two_scales(QT) ? unit * static_cast<float>(r.l1) : s0;
        float v[32];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            v[j] = static_cast<float>(static_cast<int8_t>(r.w[j >> 2] >> (8 * (j & 3)))) * (j < 16 ? s0 : s1);
            amax = fmaxf(amax, fabsf(v[j]));
        }
        amax = fmaxf(amax, swap8f<4>(amax));
        amax = fmaxf(amax, swap8f<2>(amax));
        amax = fmaxf(amax, swap8f<1>(amax));
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        wmma::U32x4 q[2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            q[j >> 2][j & 3] = quant_byte(v[j * 4], inv_s) | (quant_byte(v[j * 4 + 1], inv_s) << 8) |
                               (quant_byte(v[j * 4 + 2], inv_s) << 16) | (quant_byte(v[j * 4 + 3], inv_s) << 24);
        }
        wmma::U32x4* out = reinterpret_cast<wmma::U32x4*>(dst + ((out0 + ib) * 256 + sub * 32));
        out[0] = q[0];
        out[1] = q[1];
        if (sub == 0) dst_scales[out0 + ib] = amax * (1.0f / 127.0f);
    }
}

// f32 rows -> int8 with one scale per 256 values. One wave per block.
__global__ __launch_bounds__(256) void prompt_quant_i8_kernel(
    const float4* __restrict__ src,
    int8_t* __restrict__       dst,
    float* __restrict__        dst_scales,
    int32_t                    n_blocks
) {
    const int lane = threadIdx.x & 31;
    const int ib   = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (ib >= n_blocks) return;
    const size_t at = static_cast<size_t>(ib) * 64 + lane * 2;
    const float4 a = src[at], b = src[at + 1];
    float amax = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                       fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    amax = fmaxf(amax, swap16f(amax));
    amax = fmaxf(amax, swap_by8f(amax));
    amax = fmaxf(amax, swap8f<4>(amax));
    amax = fmaxf(amax, swap8f<2>(amax));
    amax = fmaxf(amax, swap8f<1>(amax));
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint2 q;
    q.x = quant_byte(a.x, inv_s) | (quant_byte(a.y, inv_s) << 8) | (quant_byte(a.z, inv_s) << 16) | (quant_byte(a.w, inv_s) << 24);
    q.y = quant_byte(b.x, inv_s) | (quant_byte(b.y, inv_s) << 8) | (quant_byte(b.z, inv_s) << 16) | (quant_byte(b.w, inv_s) << 24);
    reinterpret_cast<uint2*>(dst)[static_cast<size_t>(ib) * 32 + lane] = q;
    if (lane == 0) dst_scales[ib] = amax * (1.0f / 127.0f);
}

// ---------------------------------------------------------------------------
// int8 product of many experts: y[item][n] = x[row(item)][k] * w[expert][n][k].
//   - A workgroup computes up to 64 items x 256 outputs of one expert. All 8
//     waves cover the 64 items and split the outputs, 4 x 2 WMMA tiles each.
//   - 16-item tiles without items are skipped, so an expert with few tokens
//     costs few multiplies.
//   - Sums are exact int32 within 256 values of k, then go to float with the
//     scales of that block, in ascending order.
//   - kUp: x rows are picked through `x_rows`, and the result goes through the
//     activation to int8 inside the workgroup.
// ---------------------------------------------------------------------------
constexpr int kTileItems = 64;
constexpr int kTileOut   = 256;

// LDS of one workgroup.
struct ExpertLds {
    int8_t a[kTileItems][144]; // 144 B stride avoids bank conflicts
    int8_t b[kTileOut][144];
    // Scales of the current and the next block, so that a wave can still read
    // its own while the others already store the next ones.
    float sx[2][kTileItems];
    float sw[2][kTileOut];
    int   row_max[kTileItems];
};

struct ExpertArgs {
    const int8_t*   x;
    const float*    x_scales;
    const uint32_t* x_rows;
    const int8_t*   w;
    const float*    w_scales;
    void*           y;
    float*          y_scales;
    int32_t         n;
    int32_t         k;
};

// One workgroup, for (TILES - 1) * 16 < items <= TILES * 16.
template <bool kUp, int TILES>
__device__ __forceinline__ void expert_tile(
    const ExpertArgs& g, ExpertLds& s, uint32_t expert, uint32_t first_item, int items, int block_n
) {
    const int n = g.n, k = g.k;
    const int num_n = (n + kTileOut - 1) / kTileOut;
    const int cols  = min(kTileOut, n - block_n);
    const int n_blk = k >> 8;

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave_n  = (tid >> 5) * 32;
    const int idx16   = lane & 15;
    const int half16  = lane >> 4;
    const int l_col   = (tid & 7) * 16;
    const int l_row   = tid >> 3;
    const int sx_row  = tid & (kTileItems - 1);

    auto x_row = [&](int r) -> uint32_t {
        const uint32_t item = first_item + static_cast<uint32_t>(min(r, items - 1));
        if constexpr (kUp) return g.x_rows[item];
        return item;
    };
    // Byte offsets fit in 32 bits (the host checks rows * k), so an address needs
    // one vector register.
    const int8_t* w_tile = g.w + (static_cast<size_t>(expert) * n + block_n) * k;
    const float* sw_tile = g.w_scales + (static_cast<size_t>(expert) * n + block_n) * n_blk;
    uint32_t xo[2], wo[8];
    #pragma unroll
    for (int p = 0; p < 2; ++p) xo[p] = x_row(l_row + p * 32) * static_cast<uint32_t>(k) + l_col;
    #pragma unroll
    for (int p = 0; p < 8; ++p) wo[p] = static_cast<uint32_t>(min(l_row + p * 32, cols - 1)) * k + l_col;
    const uint32_t swo = static_cast<uint32_t>(min(tid, cols - 1)) * n_blk;
    const uint32_t sxo = x_row(sx_row) * n_blk;

    wmma::U32x4 pa[2], pb[8];
    float psx = 0.0f, psw = 0.0f;
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) pb[p] = *reinterpret_cast<const wmma::U32x4*>(w_tile + k0 + wmma::opaque(wo[p]));
        #pragma unroll
        for (int p = 0; p < 2; ++p) pa[p] = *reinterpret_cast<const wmma::U32x4*>(g.x + k0 + wmma::opaque(xo[p]));
    };
    auto fetch_scales = [&](int blk) {
        psw = (sw_tile + blk)[wmma::opaque(swo)];
        psx = (g.x_scales + blk)[wmma::opaque(sxo)];
    };

    wmma::F32x8 facc[TILES][2];
    wmma::I32x8 iacc[TILES][2];
    #pragma unroll
    for (int i = 0; i < TILES; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            facc[i][j] = wmma::F32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            iacc[i][j] = wmma::I32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    wmma::I8x8 fa[TILES], fb[2];
    auto read = [&](int ks) {
        const int koff = ks * 16 + half16 * 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) fb[j] = *reinterpret_cast<const wmma::I8x8*>(&s.b[wave_n + j * 16 + idx16][koff]);
        #pragma unroll
        for (int i = 0; i < TILES; ++i) fa[i] = *reinterpret_cast<const wmma::I8x8*>(&s.a[i * 16 + idx16][koff]);
    };
    auto multiply = [&]() {
        #pragma unroll
        for (int i = 0; i < TILES; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) iacc[i][j] = wmma::step_i8(fa[i], fb[j], iacc[i][j]);
        }
    };

    if constexpr (kUp) s.row_max[sx_row] = 0;
    fetch(0);
    fetch_scales(0);
    const int halves = n_blk * 2;
    for (int h = 0; h < halves; ++h) {
        const int blk = h >> 1;
        #pragma unroll
        for (int p = 0; p < 8; ++p) *reinterpret_cast<wmma::U32x4*>(&s.b[l_row + p * 32][l_col]) = pb[p];
        #pragma unroll
        for (int p = 0; p < 2; ++p) *reinterpret_cast<wmma::U32x4*>(&s.a[l_row + p * 32][l_col]) = pa[p];
        if ((h & 1) == 0) {
            s.sw[blk & 1][tid] = psw;
            s.sx[blk & 1][sx_row] = psx;
        }
        wmma::barrier_arrive();
        if (h + 1 < halves) {
            fetch((h + 1) * 128);
            if (h & 1) fetch_scales(blk + 1);
        }
        wmma::barrier_wait();

        // Kept as a loop: unrolled, the scheduler pulls all LDS reads to the
        // front and runs out of registers.
        #pragma unroll 1
        for (int ks = 0; ks < 7; ++ks) {
            read(ks);
            multiply();
        }
        read(7);
        wmma::barrier_arrive(); // the last LDS read of this half is done
        multiply();
        if (h & 1) {
            const float sw0 = s.sw[blk & 1][wave_n + idx16];
            const float sw1 = s.sw[blk & 1][wave_n + 16 + idx16];
            #pragma unroll
            for (int i = 0; i < TILES; ++i) {
                const wmma::F32x8 sx = *reinterpret_cast<const wmma::F32x8*>(&s.sx[blk & 1][i * 16 + half16 * 8]);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    facc[i][0][e] = fmaf(static_cast<float>(iacc[i][0][e]), sx[e] * sw0, facc[i][0][e]);
                    facc[i][1][e] = fmaf(static_cast<float>(iacc[i][1][e]), sx[e] * sw1, facc[i][1][e]);
                }
                iacc[i][0] = iacc[i][1] = wmma::I32x8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        wmma::barrier_wait();
    }

    const size_t item0 = first_item + half16 * 8;
    const int items_left = items - half16 * 8;
    const int gn = block_n + wave_n + idx16;
    if constexpr (kUp) {
        // Largest value of each row over the 256 outputs: 16 lanes by DPP, the
        // 8 waves through LDS. Values are >= 0, so float bits order like ints.
        #pragma unroll
        for (int i = 0; i < TILES; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v0 = prompt_relu_sqr(facc[i][0][e]), v1 = prompt_relu_sqr(facc[i][1][e]);
                facc[i][0][e] = v0;
                facc[i][1][e] = v1;
                float top = fmaxf(v0, v1);
                top = fmaxf(top, swap_by8f(top));
                top = fmaxf(top, swap8f<4>(top));
                top = fmaxf(top, swap8f<2>(top));
                top = fmaxf(top, swap8f<1>(top));
                if (idx16 == 0) atomicMax(&s.row_max[i * 16 + half16 * 8 + e], __float_as_int(top));
            }
        }
        lds_barrier();
        int8_t* out = static_cast<int8_t*>(g.y) + item0 * n + gn;
        #pragma unroll
        for (int r = 0; r < TILES * 16; ++r) {
            const int e = r & 15;
            if (e >= 8) continue;
            if (r >= items_left) break;
            const float amax = __int_as_float(s.row_max[half16 * 8 + r]);
            const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t* row = out + static_cast<size_t>(r) * n;
            row[0]  = static_cast<int8_t>(__float2int_rn(facc[r >> 4][0][e] * inv_s));
            row[16] = static_cast<int8_t>(__float2int_rn(facc[r >> 4][1][e] * inv_s));
            if (idx16 == 0 && wave_n == 0) {
                g.y_scales[(item0 + r) * num_n + (block_n >> 8)] = amax * (1.0f / 127.0f);
            }
        }
    } else {
        if (gn >= n) return;
        float* out = static_cast<float*>(g.y) + item0 * n + gn;
        #pragma unroll
        for (int r = 0; r < TILES * 16; ++r) {
            const int e = r & 15;
            if (e >= 8) continue;
            if (r >= items_left) break;
            float* row = out + static_cast<size_t>(r) * n;
            row[0] = facc[r >> 4][0][e];
            if (gn + 16 < n) row[16] = facc[r >> 4][1][e];
        }
    }
}

template <bool kUp>
__global__ __launch_bounds__(256, 2) void prompt_expert_gemm_i8_kernel(
    const int8_t* __restrict__   x,
    const float* __restrict__    x_scales,
    const uint32_t* __restrict__ x_rows,
    const int8_t* __restrict__   w,
    const float* __restrict__    w_scales,
    const uint4* __restrict__    tiles,    // {expert in batch, first item, items, 0}
    void* __restrict__           y,        // kUp: int8, else float
    float* __restrict__          y_scales, // kUp only
    int32_t                      n,
    int32_t                      k
) {
    __shared__ ExpertLds s;
    const int num_n = (n + kTileOut - 1) / kTileOut;
    const uint4 t = tiles[blockIdx.x / num_n];
    const int block_n = static_cast<int>(blockIdx.x % num_n) * kTileOut;
    const int items = static_cast<int>(t.z);
    const ExpertArgs g = {x, x_scales, x_rows, w, w_scales, y, y_scales, n, k};
    if (items > 48) {
        expert_tile<kUp, 4>(g, s, t.x, t.y, items, block_n);
    } else if (items > 32) {
        expert_tile<kUp, 3>(g, s, t.x, t.y, items, block_n);
    } else if (items > 16) {
        expert_tile<kUp, 2>(g, s, t.x, t.y, items, block_n);
    } else {
        expert_tile<kUp, 1>(g, s, t.x, t.y, items, block_n);
    }
}

// out[token] += weight * down[item] for all items of the token, in item order.
// A workgroup owns 256 columns of one token.
__global__ __launch_bounds__(64) void prompt_combine_kernel(
    const float4* __restrict__   down,       // [items][d]
    const float* __restrict__    weights,    // per item
    const uint32_t* __restrict__ tokens,     // tokens with items in this batch
    const uint32_t* __restrict__ starts,     // first entry of each token in `order`
    const uint32_t* __restrict__ order,      // items, grouped by token
    float4* __restrict__         out,        // [tokens][d]
    int32_t                      d
) {
    const int parts = d >> 8;
    const int t   = static_cast<int>(blockIdx.x) / parts;
    const int col = (static_cast<int>(blockIdx.x) % parts) * 64 + threadIdx.x;
    const size_t at = static_cast<size_t>(tokens[t]) * (d >> 2) + col;
    float4 acc = out[at];
    const uint32_t end = starts[t + 1];
    for (uint32_t i = starts[t]; i < end; ++i) {
        const uint32_t item = order[i];
        const float w = weights[item];
        const float4 v = down[static_cast<size_t>(item) * (d >> 2) + col];
        acc.x = __fadd_rn(acc.x, __fmul_rn(v.x, w));
        acc.y = __fadd_rn(acc.y, __fmul_rn(v.y, w));
        acc.z = __fadd_rn(acc.z, __fmul_rn(v.z, w));
        acc.w = __fadd_rn(acc.w, __fmul_rn(v.w, w));
    }
    out[at] = acc;
}

} // namespace

extern "C" {

int32_t my_hip_nano_prompt_decode_i8(
    const uint64_t* experts,
    int64_t         offset,
    int32_t         ggml_type,
    int8_t*         dst,
    float*          dst_scales,
    int32_t         n_experts,
    int32_t         blocks_per_expert,
    void*           stream
) {
    if (n_experts <= 0 || blocks_per_expert <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 grid(static_cast<unsigned int>(n_experts) * ((blocks_per_expert + kDecodeBlocks - 1) / kDecodeBlocks));
    hipStream_t s = static_cast<hipStream_t>(stream);
#define PROMPT_DECODE(T)                                                          \
    case T:                                                                       \
        hipLaunchKernelGGL(prompt_decode_i8_kernel<T>, grid, dim3(256), 0, s,     \
                           experts, offset, dst, dst_scales, n_experts, blocks_per_expert); \
        break
    switch (ggml_type) {
        PROMPT_DECODE(sb32::kIQ1_M);
        PROMPT_DECODE(sb32::kIQ2_XXS);
        PROMPT_DECODE(sb32::kIQ2_XS);
        PROMPT_DECODE(sb32::kIQ2_S);
        PROMPT_DECODE(sb32::kIQ3_XXS);
        PROMPT_DECODE(sb32::kIQ3_S);
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
#undef PROMPT_DECODE
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_prompt_quant_i8(
    const float* src,
    int8_t*      dst,
    float*       dst_scales,
    int32_t      n_blocks,
    void*        stream
) {
    if (n_blocks <= 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        prompt_quant_i8_kernel, dim3((n_blocks + 7) / 8), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(src), dst, dst_scales, n_blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_prompt_expert_gemm_i8(
    int32_t         up,
    const int8_t*   x,
    const float*    x_scales,
    const uint32_t* x_rows,
    const int8_t*   w,
    const float*    w_scales,
    const uint32_t* tiles,
    int32_t         n_tiles,
    void*           y,
    float*          y_scales,
    int32_t         n,
    int32_t         k,
    void*           stream
) {
    if (n_tiles <= 0 || n <= 0 || k <= 0 || (k & 255) != 0 || (up != 0 && (n & 255) != 0)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 grid(static_cast<unsigned int>(n_tiles) * ((n + kTileOut - 1) / kTileOut));
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint4* t = reinterpret_cast<const uint4*>(tiles);
    if (up != 0) {
        hipLaunchKernelGGL(prompt_expert_gemm_i8_kernel<true>, grid, dim3(256), 0, s,
                           x, x_scales, x_rows, w, w_scales, t, y, y_scales, n, k);
    } else {
        hipLaunchKernelGGL(prompt_expert_gemm_i8_kernel<false>, grid, dim3(256), 0, s,
                           x, x_scales, x_rows, w, w_scales, t, y, y_scales, n, k);
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_prompt_combine(
    const float*    down,
    const float*    weights,
    const uint32_t* tokens,
    const uint32_t* starts,
    const uint32_t* order,
    float*          out,
    int32_t         n_tokens,
    int32_t         d,
    void*           stream
) {
    if (n_tokens <= 0 || d <= 0 || (d & 255) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        prompt_combine_kernel, dim3(static_cast<unsigned int>(n_tokens) * (d >> 8)), dim3(64), 0,
        static_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(down), weights, tokens, starts, order,
        reinterpret_cast<float4*>(out), d
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
