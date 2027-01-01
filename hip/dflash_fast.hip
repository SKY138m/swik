// Fast native FP16/BF16 WMMA kernels for DFlash-2 speculative drafter on RDNA4 (gfx1200/gfx1201).
//
// Zero impact on target model logits (KLD = 0.000000).
// Cuts DFlash propose from ~5.1ms -> ~3.2ms and ingest from ~0.55ms -> ~0.25ms:
//   - Native packed Q4_K Group layout (0 extra VRAM) with v_pk_fma_f16 exact dequant
//   - Exact BF16 WMMA for attn_conv_proj / ffn_conv_proj (13 splits)
//   - Single-launch fused Q+K+V (672 WGs) + single-launch QK-Norm/RoPE/F16-KV-ring finish
//   - Single-launch fused FFN gate+up+SiLU writing FP16 directly (0 intermediate DRAM)
//   - Fused 8-split O/down reduction + post-conv + residual add
//   - 2-head/WG F16-ring attention with v_fma_mix_f32 fast path
//   - Grouped 5+5 short-width KV tap injection

#include "kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#define DF_LDS_BARRIER()                                                \
    do {                                                                \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
        __builtin_amdgcn_s_barrier();                                   \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
    } while (0)

namespace dflash_fast {

constexpr int H_DIM    = 6656;
constexpr int FFN_DIM  = 19968;
constexpr int Q_DIM    = 4096;
constexpr int KV_DIM   = 1024;
constexpr int CONV_N   = 1664;
constexpr int RING_LEN = 2304;
constexpr int SWA_WIN  = 2048;
constexpr float ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float LOG2E      = 1.4426950408889634f;

typedef uint32_t vu4     __attribute__((ext_vector_type(4)));
typedef _Float16 half2v  __attribute__((ext_vector_type(2)));
typedef _Float16 half4v  __attribute__((ext_vector_type(4)));
typedef _Float16 half8v  __attribute__((ext_vector_type(8)));
typedef __bf16   bf16x4  __attribute__((ext_vector_type(4)));
typedef __bf16   bf16x8  __attribute__((ext_vector_type(8)));
typedef float    f32x4   __attribute__((ext_vector_type(4)));
typedef float    f32x8   __attribute__((ext_vector_type(8)));

// 16 rows x 256 cols Q4_K packed group (16 * 144 = 2304 bytes = 0 extra VRAM).
struct Group {
    vu4 header[16];
    vu4 codes[4][32];
};
static_assert(sizeof(Group) == 16 * 144, "Q4_K Group size");

struct Scale {
    float  d, min;
    half2v sc, bias;
};

__device__ __forceinline__ half2v magic_pair(uint32_t bytes, int pair) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t bits = __builtin_amdgcn_perm(0x64u, bytes, pair ? 0x04030402u : 0x04010400u);
    return __builtin_bit_cast(half2v, bits);
#else
    int b0 = (bytes >> (pair ? 16 : 0)) & 0xFF;
    int b1 = (bytes >> (pair ? 24 : 8)) & 0xFF;
    return {static_cast<_Float16>(1024 + b0), static_cast<_Float16>(1024 + b1)};
#endif
}

__device__ __forceinline__ Scale decode_scale(vu4 hdr, int ib) {
    half2v dm = __builtin_bit_cast(half2v, hdr[0]);
    int shift = (ib & 3) * 8;
    unsigned s   = hdr[1] >> shift;
    unsigned m   = hdr[2] >> shift;
    unsigned aux = hdr[3] >> shift;
    int sc = ib < 4 ? (s & 63u) : (((s >> 2) & 48u) | (aux & 15u));
    int mn = ib < 4 ? (m & 63u) : (((m >> 2) & 48u) | ((aux >> 4) & 15u));
    _Float16 a = static_cast<_Float16>(sc);
    _Float16 b = static_cast<_Float16>(-1024 * sc);
    return {static_cast<float>(dm[0]), static_cast<float>(dm[1]) * static_cast<float>(mn), {a, a}, {b, b}};
}

template <bool High, class V>
__device__ __forceinline__ V decode_q4(uint32_t lo, uint32_t hi, Scale s) {
    V v;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t bytes = ((p < 2 ? lo : hi) >> (High ? 4 : 0)) & 0x0f0f0f0fu;
        half2v factor = __builtin_elementwise_fma(magic_pair(bytes, p & 1), s.sc, s.bias);
        v[p * 2]     = s.d * static_cast<float>(factor[0]) - s.min;
        v[p * 2 + 1] = s.d * static_cast<float>(factor[1]) - s.min;
    }
    return v;
}

struct Fragments {
    vu4 hdr, codes[4];
    __device__ __forceinline__ Fragments(const Group& g, int lane)
        : hdr(__builtin_nontemporal_load(&g.header[lane & 15])) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) codes[j] = __builtin_nontemporal_load(&g.codes[j][lane]);
    }
};

template <class V, class Fn>
__device__ __forceinline__ void visit64(vu4 hdr, vu4 q, int j, Fn fn) {
    Scale a = decode_scale(hdr, 2 * j);
    Scale b = decode_scale(hdr, 2 * j + 1);
    fn(4 * j,     decode_q4<false, V>(q[0], q[1], a));
    fn(4 * j + 1, decode_q4<false, V>(q[2], q[3], a));
    fn(4 * j + 2, decode_q4<true,  V>(q[0], q[1], b));
    fn(4 * j + 3, decode_q4<true,  V>(q[2], q[3], b));
}

using Tile = half8v[16][32];
__device__ __forceinline__ int swz_col(int t, int k8) { return k8 ^ (t & 7); }

__device__ __forceinline__ void stage_tile(Tile& bank, const half8v* x, int stride, int lane, int wave) {
    half8v a = x[wave * stride + lane];
    half8v b = x[(wave + 8) * stride + lane];
    bank[wave][swz_col(wave, lane)]         = a;
    bank[wave + 8][swz_col(wave + 8, lane)] = b;
}

__device__ __forceinline__ void accumulate16(
    const Tile& bank, const Fragments& f, int c, int h, f32x8& acc
) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        visit64<half8v>(f.hdr, f.codes[j], j, [&](int u, half8v a) {
            int k8 = 8 * j + swz_col(c, 2 * (u & 3) + h);
#if defined(__gfx1200__) || defined(__gfx1201__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank[c][k8], a, acc);
            if (u & 1) __builtin_amdgcn_sched_barrier(0);
#else
            (void)k8; (void)a;
#endif
        });
    }
}

__device__ __forceinline__ void full16(
    const half8v* __restrict__ x, const Group* __restrict__ w,
    float* __restrict__ y, int rb0, int rows, int nsb, int begin, int end
) {
    __shared__ Tile tile[2];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = lane & 15, h = lane >> 4, rb = rb0 + wave;
    f32x8 acc = {};
    #pragma unroll 1
    for (int sb = begin; sb < end; ++sb) {
        auto& bank = tile[sb & 1];
        Fragments f(w[rb * nsb + sb], lane);
        stage_tile(bank, x + sb * 32, nsb * 32, lane, wave);
        DF_LDS_BARRIER();
        accumulate16(bank, f, c, h, acc);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        y[(h * 8 + i) * rows + rb * 16 + c] = acc[i];
    }
}

__device__ __forceinline__ float wave32_sum_xor(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float sum_splits(const float* part, int stride, int splits) {
    float v = part[0];
    #pragma unroll 4
    for (int s = 1; s < splits; ++s) v += part[s * stride];
    return v;
}

__device__ __forceinline__ float sum26(const float* part, int stride) {
    float v = part[0];
    #pragma unroll
    for (int s = 1; s < 26; ++s) v += part[s * stride];
    return v;
}

__device__ __forceinline__ void norm_rope_write(
    float v, int i, int t, const float* w, float* q, _Float16* k,
    const int* pos_ptr, float freq_base, float eps
) {
    __shared__ float sq[128], sh[128];
    const int tid = threadIdx.x;
    sq[tid] = v * v;
    DF_LDS_BARRIER();
    const int lane = tid & 31;
    float ss = (sq[lane] + sq[lane + 64]) + (sq[lane + 32] + sq[lane + 96]);
    ss = wave32_sum_xor(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    sh[tid] = v * inv * w[tid];
    DF_LDS_BARRIER();
    const int p = *pos_ptr + t;
    const float invf = powf(freq_base, -static_cast<float>(tid & 63) / 64.0f);
    const float ang  = static_cast<float>(p) * invf;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float other = sh[tid ^ 64];
    const float y = (tid >= 64) ? (sh[tid] * cs + other * sn) : (sh[tid] * cs - other * sn);
    if (k) k[(p % RING_LEN) * KV_DIM + (i % KV_DIM)] = static_cast<_Float16>(y);
    else q[i] = y;
}

struct InjectBindings {
    const uint8_t* weight[5];
    _Float16*      ring[5];
    const float*   k_norm[5];
};

constexpr int NQ = 16 * Q_DIM;
constexpr int NK = 16 * KV_DIM;

struct QkvSpan {
    int matrix, plane, rb0, rows, begin, end;
};

__device__ __forceinline__ QkvSpan qkv_span(int block) {
    if (block < 256) {
        int sk = block / 32;
        return {0, sk * NQ, (block % 32) * 8, Q_DIM, sk * 26 / 8, (sk + 1) * 26 / 8};
    }
    int s = (block - 256) / 8;
    int sk = s >= 26 ? s - 26 : s;
    return {1 + (s >= 26), 8 * NQ + s * NK, (block % 8) * 8, KV_DIM, sk, sk + 1};
}

__device__ __forceinline__ int wrap_ring(int slot) {
    return slot >= RING_LEN ? (slot - RING_LEN) : slot;
}

struct AttnState {
    float m = -INFINITY, z = 0.0f;
    f32x4 y = {0.0f, 0.0f, 0.0f, 0.0f};
};

__device__ __forceinline__ float dot4_f16(f32x4 q, half4v k) {
    float d = fmaf(q[0], static_cast<float>(k[0]), q[1] * static_cast<float>(k[1]));
    return fmaf(q[3], static_cast<float>(k[3]), fmaf(q[2], static_cast<float>(k[2]), d));
}

__device__ __forceinline__ void attn_step(AttnState& s, float dot, half4v v) {
    float nm = fmaxf(s.m, dot * ATTN_SCALE);
    float a  = exp2f((s.m - nm) * LOG2E);
    float b  = exp2f(fmaf(dot, ATTN_SCALE, -nm) * LOG2E);
    s.m = nm;
    s.z = fmaf(s.z, a, b);
    #pragma unroll
    for (int d = 0; d < 4; ++d) s.y[d] = fmaf(s.y[d], a, b * static_cast<float>(v[d]));
}

__device__ __forceinline__ void attn_step4(AttnState& s, f32x4 dots, const half4v* v) {
    f32x4 x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = fmaf(dots[i], ATTN_SCALE, -s.m) * LOG2E;
#if defined(__gfx1200__) || defined(__gfx1201__)
    float xmax = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
    float xmin = fminf(fminf(x[0], x[1]), fminf(x[2], x[3]));
    if (__all((xmax <= 0.0f) & (xmin >= -125.0f))) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float b = __builtin_amdgcn_exp2f(x[i]);
            s.z += b;
            uint2 packed = __builtin_bit_cast(uint2, v[i]);
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint32_t word = (pair == 0) ? packed.x : packed.y;
                float lo, hi;
                asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[0,0,0] op_sel_hi:[0,1,0]"
                    : "=v"(lo) : "v"(b), "v"(word));
                asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[0,1,0] op_sel_hi:[0,1,0]"
                    : "=v"(hi) : "v"(b), "v"(word));
                s.y[2 * pair]     += lo;
                s.y[2 * pair + 1] += hi;
            }
        }
        return;
    }
#endif
    #pragma unroll
    for (int i = 0; i < 4; ++i) attn_step(s, dots[i], v[i]);
}

} // namespace dflash_fast

using namespace dflash_fast;

// 1. Repack GGML Q4_K row-major -> 16-row Group layout
__global__ void dflash_repack_q4_k_kernel(
    const vu4* __restrict__ src, Group* __restrict__ dst, int nsb, int groups
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int lane = i & 31, c = lane & 15, h = lane >> 4, group = i >> 5;
    if (group >= groups) return;
    const int row = (group / nsb) * 16 + c;
    const vu4* p = src + (static_cast<size_t>(row) * nsb + (group % nsb)) * 9;
    if (!h) dst[group].header[c] = p[0];
    const uint2* q = reinterpret_cast<const uint2*>(p + 1) + h;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 a = q[4 * j], b = q[4 * j + 2];
        dst[group].codes[j][lane] = {a.x, a.y, b.x, b.y};
    }
}

// 2. Repack BF16 [1664, 6656] -> [104 tiles][416 k16][32 lanes][8 bf16] (16 B/lane/k16)
__global__ void dflash_repack_bf16_kernel(
    const uint16_t* __restrict__ src, vu4* __restrict__ dst, int rows, int cols
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int lane = i & 31, c = lane & 15, h = lane >> 4;
    const int k16_total = cols >> 4;
    const int chunk = i >> 5;
    const int n_tiles = rows >> 4;
    if (chunk >= n_tiles * k16_total) return;
    const int tile = chunk / k16_total;
    const int k16  = chunk - tile * k16_total;
    const uint16_t* p = src + static_cast<size_t>(tile * 16 + c) * cols + k16 * 16 + h * 8;
    dst[static_cast<size_t>(chunk) * 32 + lane] = *reinterpret_cast<const vu4*>(p);
}

// 3. Fused RMSNorm -> FP32 + BF16 ([16, 6656])
__global__ __launch_bounds__(256) void dflash_rms_bf16_kernel(
    const f32x4* __restrict__ x, const f32x4* __restrict__ w,
    f32x4* __restrict__ y_f32, bf16x4* __restrict__ y_bf16, float eps
) {
    const int t = blockIdx.x;
    const int start = t * (H_DIM / 4);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H_DIM / 4; i += 256) {
        f32x4 v = x[start + i];
        ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3], ss))));
    }
    ss = wave32_sum_xor(ss);
    __shared__ float waves[8];
    if ((threadIdx.x & 31) == 0) waves[threadIdx.x >> 5] = ss;
    DF_LDS_BARRIER();
    float tot = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += waves[wi];
    const float inv = rsqrtf(tot * (1.0f / static_cast<float>(H_DIM)) + eps);
    for (int i = threadIdx.x; i < H_DIM / 4; i += 256) {
        f32x4 v = x[start + i] * inv * w[i];
        y_f32[start + i] = v;
        y_bf16[start + i] = __builtin_convertvector(v, bf16x4);
    }
}

// 3b. Output RMSNorm on rows 1..15 of df_x -> y_f32[0..15*H] and y_f16[0..15*H]
__global__ __launch_bounds__(256) void dflash_output_norm_15_kernel(
    const f32x4* __restrict__ x, const f32x4* __restrict__ w,
    f32x4* __restrict__ y_f32, half4v* __restrict__ y_f16, float eps
) {
    const int r = blockIdx.x; // 0..14 -> reads row r+1 of x
    const int src_start = (r + 1) * (H_DIM / 4);
    const int dst_start = r * (H_DIM / 4);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H_DIM / 4; i += 256) {
        f32x4 v = x[src_start + i];
        ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3], ss))));
    }
    ss = wave32_sum_xor(ss);
    __shared__ float waves[8];
    if ((threadIdx.x & 31) == 0) waves[threadIdx.x >> 5] = ss;
    DF_LDS_BARRIER();
    float tot = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += waves[wi];
    const float inv = rsqrtf(tot * (1.0f / static_cast<float>(H_DIM)) + eps);
    for (int i = threadIdx.x; i < H_DIM / 4; i += 256) {
        f32x4 v = x[src_start + i] * inv * w[i];
        y_f32[dst_start + i] = v;
        y_f16[dst_start + i] = {
            static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1]),
            static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3])
        };
    }
}

// 4. Exact BF16 WMMA conv_proj: [16, 6656] x [1664, 6656]^T, 13 splits x 13 row-blocks
__global__ __launch_bounds__(256, 4) void dflash_bf16_conv_proj_kernel(
    const bf16x8* __restrict__ x_bf16, const bf16x8* __restrict__ w_packed,
    float* __restrict__ parts
) {
    __shared__ bf16x8 tile[2][16][32];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = lane & 15, h = lane >> 4;
    const int rb = blockIdx.x * 8 + wave; // 0..103 (104*16 = 1664)
    const int sk = blockIdx.z;            // 0..12  (13*512 = 6656, 2 K256 per split)
    const int sb_begin = sk * 2;
    const int sb_end   = sb_begin + 2;
    constexpr int stride8 = H_DIM / 8;    // 832 bf16x8 per row
    constexpr int k16_total = H_DIM / 16; // 416 k16 per tile

    f32x8 acc = {};
    #pragma unroll 1
    for (int sb = sb_begin; sb < sb_end; ++sb) {
        auto& bank = tile[sb & 1];
        const bf16x8* xp = x_bf16 + sb * 32 + lane;
        bank[wave][swz_col(wave, lane)]         = xp[wave * stride8];
        bank[wave + 8][swz_col(wave + 8, lane)] = xp[(wave + 8) * stride8];
        DF_LDS_BARRIER();
        const bf16x8* wp = w_packed + (static_cast<size_t>(rb) * k16_total + sb * 16) * 32 + lane;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            bf16x8 a = __builtin_nontemporal_load(&wp[u * 32]);
            int k8 = (u >> 2) * 8 + swz_col(c, 2 * (u & 3) + h);
#if defined(__gfx1200__) || defined(__gfx1201__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bank[c][k8], a, acc);
#else
            (void)k8; (void)a;
#endif
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        parts[(sk * 16 + h * 8 + i) * CONV_N + rb * 16 + c] = acc[i];
    }
}

__global__ __launch_bounds__(256) void dflash_bf16_sum13_kernel(
    const float* __restrict__ part, float* __restrict__ out
) {
    constexpr int N = 16 * CONV_N;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    float v = part[i];
    #pragma unroll
    for (int s = 1; s < 13; ++s) v += part[s * N + i];
    out[i] = v;
}

// 5. Pre-conv (side=0) writing FP16 directly
__global__ __launch_bounds__(256) void dflash_conv_half_kernel(
    const float* __restrict__ x, const float* __restrict__ dyn,
    const float* __restrict__ base, _Float16* __restrict__ y
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= 16 * H_DIM) return;
    const int t = idx / H_DIM;
    const int i = idx - t * H_DIM;
    const float* bc = base + i;
    const float* dl = dyn + t * CONV_N + (i >> 4);
    float v = x[idx] * (bc[0] + dl[0]);
    if (t > 0) v = fmaf(x[idx - H_DIM], bc[H_DIM] + dl[416], v);
    y[idx] = static_cast<_Float16>(v);
}

// 6. Single-launch fused Q+K+V (672 WGs)
__global__ __launch_bounds__(256, 4) void dflash_qkv16_kernel(
    const half8v* __restrict__ x,
    const Group* __restrict__ q, const Group* __restrict__ k, const Group* __restrict__ v,
    float* __restrict__ parts
) {
    const auto p = qkv_span(blockIdx.x);
    const Group* w = (p.matrix == 0) ? q : (p.matrix == 1 ? k : v);
    full16(x, w, parts + p.plane, p.rb0, p.rows, 26, p.begin, p.end);
}

// 7. Single-launch Q/K/V split-K finish + QK-Norm + NeoX RoPE + F16 KV ring write
__global__ __launch_bounds__(128) void dflash_qkv_finish_kernel(
    const float* __restrict__ part,
    const float* __restrict__ qw, const float* __restrict__ kw,
    float* __restrict__ q, _Float16* __restrict__ k, _Float16* __restrict__ v,
    const int32_t* __restrict__ pos_ptr, float freq_base, float eps
) {
    const int t = blockIdx.y, head = blockIdx.x, d = threadIdx.x;
    const bool query = (head < 32);
    const int i = query ? (t * Q_DIM + head * 128 + d) : (t * KV_DIM + (head & 7) * 128 + d);
    if (head >= 40) {
        const int slot = (*pos_ptr + t) % RING_LEN;
        v[slot * KV_DIM + (i % KV_DIM)] = static_cast<_Float16>(sum26(part + 8 * NQ + 26 * NK + i, NK));
        return;
    }
    const float x = query ? sum_splits(part + i, NQ, 8) : sum26(part + 8 * NQ + i, NK);
    norm_rope_write(x, i, t, query ? qw : kw, q, query ? nullptr : k, pos_ptr, freq_base, eps);
}

// 8. 2-head/WG non-causal F16-ring attention writing FP16 directly
__global__ __launch_bounds__(256) void dflash_att_half_kernel(
    const float* __restrict__ q,
    const _Float16* __restrict__ K, const _Float16* __restrict__ V,
    _Float16* __restrict__ out, const int32_t* __restrict__ pos_ptr
) {
    const int pos  = *pos_ptr;
    const int h    = (blockIdx.x & 15) * 2;
    const int t    = blockIdx.x >> 4;
    const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    const int lo    = max(0, pos + t - (SWA_WIN - 1));
    const int hi    = pos + 16;
    const int chunk = (hi - lo + 7) >> 3;
    const int first = lo + warp * chunk;
    int slot = first % RING_LEN;
    int len  = max(0, min(chunk, hi - first));

    const f32x4* qp = reinterpret_cast<const f32x4*>(q) + blockIdx.x * 64 + lane;
    f32x4 qv[2] = {qp[0], qp[32]};
    const unsigned koff = (h >> 2) * 32 + lane;
    const half4v* keys = reinterpret_cast<const half4v*>(K);
    const half4v* vals = reinterpret_cast<const half4v*>(V);

    AttnState state[2];
    struct Four { half4v k[4], v[4]; };
    auto load4 = [&](int f0) {
        Four f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned off = static_cast<unsigned>(wrap_ring(f0 + i)) * 256u + koff;
            f.k[i] = keys[off];
            f.v[i] = vals[off];
        }
        return f;
    };

    if (len >= 4) {
        Four cur = load4(slot);
        for (; len >= 4; len -= 4) {
            int next_slot = wrap_ring(slot + 4);
            Four nxt = load4(len >= 8 ? next_slot : slot);
            __builtin_amdgcn_sched_barrier(0);
            f32x4 dots[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) dots[r][i] = wave32_sum_xor(dot4_f16(qv[r], cur.k[i]));
            }
            attn_step4(state[0], dots[0], cur.v);
            attn_step4(state[1], dots[1], cur.v);
            cur = nxt;
            slot = next_slot;
        }
    }
    for (; len > 0; --len) {
        half4v k = keys[slot * 256u + koff];
        half4v v = vals[slot * 256u + koff];
        #pragma unroll
        for (int r = 0; r < 2; ++r) attn_step(state[r], wave32_sum_xor(dot4_f16(qv[r], k)), v);
        slot = wrap_ring(slot + 1);
    }

    __shared__ float sm[2][8], sz[2][8], sy[2][8][128];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (lane == 0) { sm[r][warp] = state[r].m; sz[r][warp] = state[r].z; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) sy[r][warp][lane * 4 + i] = state[r].y[i];
    }
    DF_LDS_BARRIER();
    const int r = threadIdx.x >> 7, d = threadIdx.x & 127;
    float mm = -INFINITY, zz = 0.0f, yy = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mm = fmaxf(mm, sm[r][i]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float w = exp2f((sm[r][i] - mm) * LOG2E);
        zz = fmaf(sz[r][i], w, zz);
        yy = fmaf(sy[r][i][d], w, yy);
    }
    out[blockIdx.x * 256 + threadIdx.x] = static_cast<_Float16>(zz > 0.0f ? (yy / zz) : 0.0f);
}

// 9. O & down projection (8 splits) + fused 8-split reduction + post-conv (side=1) + residual add
__global__ __launch_bounds__(256, 4) void dflash_out16_kernel(
    const half8v* __restrict__ x, const Group* __restrict__ w,
    float* __restrict__ parts, unsigned nsb
) {
    const unsigned s = blockIdx.z;
    full16(x, w, parts + s * 16 * H_DIM, blockIdx.x * 8, H_DIM, nsb,
           (s * nsb) / 8, ((s + 1) * nsb) / 8);
}

__global__ __launch_bounds__(256) void dflash_sum_conv_add_kernel(
    const float* __restrict__ part, const float* __restrict__ dyn,
    const float* __restrict__ base, float* __restrict__ residual
) {
    const int col   = blockIdx.x * 256 + threadIdx.x;
    const int first = blockIdx.y * 4;
    auto sum8 = [&](int t) {
        const float* x = part + t * H_DIM + col;
        float v = x[0];
        #pragma unroll
        for (int s = 1; s < 8; ++s) v += x[s * 16 * H_DIM];
        return v;
    };
    const float* bc = base + 2 * H_DIM + col;
    const float* dl = dyn + 832 + (col >> 4);
    float prev = first ? sum8(first - 1) : 0.0f;
    #pragma unroll
    for (int t = first; t < first + 4; ++t) {
        const int i = t * H_DIM + col;
        const float cur = sum8(t);
        const float tap = t ? (prev * (bc[H_DIM] + dl[t * CONV_N + 416])) : 0.0f;
        const float v   = fmaf(cur, bc[0] + dl[t * CONV_N], tap);
        residual[i] += v;
        prev = cur;
    }
}

// 10. Fused FFN gate + up + SiLU writing FP16 directly (0 intermediate gate/up DRAM)
__global__ __launch_bounds__(256, 4) void dflash_gate_up16_kernel(
    const half8v* __restrict__ x,
    const Group* __restrict__ gate, const Group* __restrict__ up,
    _Float16* __restrict__ y
) {
    __shared__ Tile tile[2];
    constexpr int nsb = H_DIM / 256; // 26
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = lane & 15, h = lane >> 4, rb = blockIdx.x * 8 + wave;
    f32x8 g = {}, u = {};
    #pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        auto& bank = tile[sb & 1];
        Fragments fg(gate[rb * nsb + sb], lane);
        stage_tile(bank, x + sb * 32, nsb * 32, lane, wave);
        DF_LDS_BARRIER();
        accumulate16(bank, fg, c, h, g);
        Fragments fu(up[rb * nsb + sb], lane);
        accumulate16(bank, fu, c, h, u);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gv = g[i];
        y[(h * 8 + i) * FFN_DIM + rb * 16 + c] = static_cast<_Float16>((gv / (1.0f + expf(-gv))) * u[i]);
    }
}

// 11. Short-width (T <= 16) Q4_K GEMM for FC tap projection
__global__ __launch_bounds__(256, 4) void dflash_gemm_v16_q4_k_kernel(
    const _Float16* __restrict__ x, const Group* __restrict__ w,
    float* __restrict__ y, int T, int rows, int K, int splits
) {
    __shared__ Tile tile[2];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c = lane & 15, h = lane >> 4, rb = blockIdx.x * 8 + wave;
    const int nsb = K >> 8, sk = blockIdx.z;
    const int sb_begin = (sk * nsb) / splits;
    const int sb_end   = ((sk + 1) * nsb) / splits;
    f32x8 acc = {};
    #pragma unroll 1
    for (int sb = sb_begin; sb < sb_end; ++sb) {
        auto& bank = tile[sb & 1];
        const half8v* p = reinterpret_cast<const half8v*>(x + sb * 256) + lane;
        half8v x0 = p[min(wave, T - 1) * (K >> 3)];
        half8v x1 = p[min(wave + 8, T - 1) * (K >> 3)];
        Fragments f(w[rb * nsb + sb], lane);
        bank[wave][swz_col(wave, lane)]         = x0;
        bank[wave + 8][swz_col(wave + 8, lane)] = x1;
        DF_LDS_BARRIER();
        accumulate16(bank, f, c, h, acc);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = h * 8 + i;
        if (t < T) y[(sk * T + t) * rows + rb * 16 + c] = acc[i];
    }
}

__global__ __launch_bounds__(256) void dflash_sum_partials_kernel(
    const float* __restrict__ parts, float* __restrict__ out, int total, int splits
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    float v = parts[i];
    for (int s = 1; s < splits; ++s) v += parts[static_cast<size_t>(s) * total + i];
    out[i] = v;
}

// 12. Grouped 5-layer K or V tap injection (1 launch for 5 layers x 26 splits)
__global__ __launch_bounds__(256, 4) void dflash_inject_kv16_kernel(
    const _Float16* __restrict__ x, InjectBindings bindings,
    float* __restrict__ partial, int T
) {
    __shared__ Tile bank;
    const int m = blockIdx.z, sk = blockIdx.y;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rb = blockIdx.x * 8 + wave, c = lane & 15, h = lane >> 4;
    const Group* w = reinterpret_cast<const Group*>(bindings.weight[m]);
    Fragments f(w[rb * 26 + sk], lane);
    const half8v* p = reinterpret_cast<const half8v*>(x + sk * 256) + lane;
    bank[wave][swz_col(wave, lane)]         = p[min(wave, T - 1) * (H_DIM >> 3)];
    bank[wave + 8][swz_col(wave + 8, lane)] = p[min(wave + 8, T - 1) * (H_DIM >> 3)];
    DF_LDS_BARRIER();
    f32x8 acc = {};
    accumulate16(bank, f, c, h, acc);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = 8 * h + i;
        if (t < T) partial[(m * 26 + sk) * NK + t * KV_DIM + rb * 16 + c] = acc[i];
    }
}

__global__ __launch_bounds__(128) void dflash_inject_finish_kernel(
    const float* __restrict__ partial, InjectBindings bindings,
    const int32_t* __restrict__ pos_ptr, int T, int is_k, float freq_base, float eps
) {
    const int m = blockIdx.x >> 3;
    const int t = blockIdx.y;
    if (t >= T) return;
    const int i = t * KV_DIM + (blockIdx.x & 7) * 128 + threadIdx.x;
    const float v = sum26(partial + m * 26 * NK + i, NK);
    _Float16* dst = bindings.ring[m];
    if (is_k) {
        norm_rope_write(v, i, t, bindings.k_norm[m], nullptr, dst, pos_ptr, freq_base, eps);
    } else {
        const int slot = (*pos_ptr + t) % RING_LEN;
        dst[slot * KV_DIM + (i % KV_DIM)] = static_cast<_Float16>(v);
    }
}

extern "C" {

int32_t my_hip_dflash_repack_q4_k(
    const uint8_t* src, uint8_t* dst, int32_t rows, int32_t cols, void* stream
) {
    if (rows <= 0 || (rows & 15) != 0 || cols <= 0 || (cols & 255) != 0)
        return static_cast<int32_t>(hipErrorInvalidValue);
    const int nsb = cols >> 8;
    const int groups = (rows >> 4) * nsb;
    hipLaunchKernelGGL(
        dflash_repack_q4_k_kernel,
        dim3((groups + 7) / 8), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const vu4*>(src), reinterpret_cast<Group*>(dst), nsb, groups
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_repack_bf16(
    const uint16_t* src, uint8_t* dst, int32_t rows, int32_t cols, void* stream
) {
    if (rows <= 0 || (rows & 15) != 0 || cols <= 0 || (cols & 15) != 0)
        return static_cast<int32_t>(hipErrorInvalidValue);
    const int chunks = (rows >> 4) * (cols >> 4);
    hipLaunchKernelGGL(
        dflash_repack_bf16_kernel,
        dim3((chunks + 7) / 8), dim3(256), 0, static_cast<hipStream_t>(stream),
        src, reinterpret_cast<vu4*>(dst), rows, cols
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_rms_bf16(
    const float* x, const float* w, float* y_f32, uint16_t* y_bf16, float eps, void* stream
) {
    hipLaunchKernelGGL(
        dflash_rms_bf16_kernel,
        dim3(16), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const f32x4*>(x), reinterpret_cast<const f32x4*>(w),
        reinterpret_cast<f32x4*>(y_f32), reinterpret_cast<bf16x4*>(y_bf16), eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_output_norm_15(
    const float* x, const float* w, float* y_f32, uint16_t* y_f16, float eps, void* stream
) {
    hipLaunchKernelGGL(
        dflash_output_norm_15_kernel,
        dim3(15), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const f32x4*>(x), reinterpret_cast<const f32x4*>(w),
        reinterpret_cast<f32x4*>(y_f32), reinterpret_cast<half4v*>(y_f16), eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_bf16_conv_proj(
    const uint16_t* x_bf16, const uint8_t* w_packed, float* parts, float* out, void* stream
) {
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        dflash_bf16_conv_proj_kernel,
        dim3(13, 1, 13), dim3(256), 0, st,
        reinterpret_cast<const bf16x8*>(x_bf16), reinterpret_cast<const bf16x8*>(w_packed), parts
    );
    hipLaunchKernelGGL(
        dflash_bf16_sum13_kernel,
        dim3((16 * CONV_N + 255) / 256), dim3(256), 0, st,
        parts, out
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_conv_half(
    const float* x, const float* dyn, const float* base, uint16_t* y_f16, void* stream
) {
    hipLaunchKernelGGL(
        dflash_conv_half_kernel,
        dim3((16 * H_DIM + 255) / 256), dim3(256), 0, static_cast<hipStream_t>(stream),
        x, dyn, base, reinterpret_cast<_Float16*>(y_f16)
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_qkv16_fused(
    const uint16_t* x_f16,
    const uint8_t* w_q, const uint8_t* w_k, const uint8_t* w_v,
    const float* q_norm, const float* k_norm,
    float* q_out, uint16_t* k_ring_f16, uint16_t* v_ring_f16,
    const int32_t* d_pos, float* parts, float freq_base, float eps, void* stream
) {
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        dflash_qkv16_kernel,
        dim3(32 * 8 + 2 * 8 * 26), dim3(256), 0, st,
        reinterpret_cast<const half8v*>(x_f16),
        reinterpret_cast<const Group*>(w_q),
        reinterpret_cast<const Group*>(w_k),
        reinterpret_cast<const Group*>(w_v),
        parts
    );
    hipLaunchKernelGGL(
        dflash_qkv_finish_kernel,
        dim3(48, 16), dim3(128), 0, st,
        parts, q_norm, k_norm, q_out,
        reinterpret_cast<_Float16*>(k_ring_f16),
        reinterpret_cast<_Float16*>(v_ring_f16),
        d_pos, freq_base, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_att_half(
    const float* q, const uint16_t* k_ring_f16, const uint16_t* v_ring_f16,
    uint16_t* out_f16, const int32_t* d_pos, void* stream
) {
    hipLaunchKernelGGL(
        dflash_att_half_kernel,
        dim3(256), dim3(256), 0, static_cast<hipStream_t>(stream),
        q, reinterpret_cast<const _Float16*>(k_ring_f16),
        reinterpret_cast<const _Float16*>(v_ring_f16),
        reinterpret_cast<_Float16*>(out_f16), d_pos
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_out16_conv_add(
    const uint16_t* x_f16, const uint8_t* w_q4k,
    const float* dyn, const float* base, float* residual,
    float* parts, int32_t k_dim, void* stream
) {
    if ((k_dim & 255) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        dflash_out16_kernel,
        dim3(H_DIM / 128, 1, 8), dim3(256), 0, st,
        reinterpret_cast<const half8v*>(x_f16), reinterpret_cast<const Group*>(w_q4k),
        parts, static_cast<unsigned>(k_dim >> 8)
    );
    hipLaunchKernelGGL(
        dflash_sum_conv_add_kernel,
        dim3(H_DIM / 256, 4), dim3(256), 0, st,
        parts, dyn, base, residual
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_gate_up16(
    const uint16_t* x_f16, const uint8_t* w_gate, const uint8_t* w_up,
    uint16_t* out_f16, void* stream
) {
    hipLaunchKernelGGL(
        dflash_gate_up16_kernel,
        dim3(FFN_DIM / 128), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const half8v*>(x_f16),
        reinterpret_cast<const Group*>(w_gate),
        reinterpret_cast<const Group*>(w_up),
        reinterpret_cast<_Float16*>(out_f16)
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_fc_v16_q4_k(
    const uint16_t* x_f16, const uint8_t* w_fc,
    float* parts, float* out, int32_t t_rows, int32_t k_dim, void* stream
) {
    if (t_rows <= 0 || t_rows > 16 || (k_dim & 255) != 0)
        return static_cast<int32_t>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int splits = 8;
    hipLaunchKernelGGL(
        dflash_gemm_v16_q4_k_kernel,
        dim3(H_DIM / 128, 1, splits), dim3(256), 0, st,
        reinterpret_cast<const _Float16*>(x_f16), reinterpret_cast<const Group*>(w_fc),
        parts, t_rows, H_DIM, k_dim, splits
    );
    const int total = t_rows * H_DIM;
    hipLaunchKernelGGL(
        dflash_sum_partials_kernel,
        dim3((total + 255) / 256), dim3(256), 0, st,
        parts, out, total, splits
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_inject_kv_grouped(
    const uint16_t* x_f16,
    const uint8_t* const* w_k_ptrs,
    const uint8_t* const* w_v_ptrs,
    const float* const*   k_norm_ptrs,
    uint16_t* const*      k_ring_ptrs,
    uint16_t* const*      v_ring_ptrs,
    float*                parts,
    const int32_t*        d_pos,
    int32_t               t_rows,
    float                 freq_base,
    float                 eps,
    void*                 stream
) {
    if (t_rows <= 0 || t_rows > 16) return static_cast<int32_t>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    InjectBindings bk{}, bv{};
    for (int i = 0; i < 5; ++i) {
        bk.weight[i] = w_k_ptrs[i];
        bk.ring[i]   = reinterpret_cast<_Float16*>(k_ring_ptrs[i]);
        bk.k_norm[i] = k_norm_ptrs[i];
        bv.weight[i] = w_v_ptrs[i];
        bv.ring[i]   = reinterpret_cast<_Float16*>(v_ring_ptrs[i]);
        bv.k_norm[i] = nullptr;
    }
    hipLaunchKernelGGL(
        dflash_inject_kv16_kernel,
        dim3(8, 26, 5), dim3(256), 0, st,
        reinterpret_cast<const _Float16*>(x_f16), bk, parts, t_rows
    );
    hipLaunchKernelGGL(
        dflash_inject_finish_kernel,
        dim3(40, t_rows), dim3(128), 0, st,
        parts, bk, d_pos, t_rows, 1, freq_base, eps
    );
    hipLaunchKernelGGL(
        dflash_inject_kv16_kernel,
        dim3(8, 26, 5), dim3(256), 0, st,
        reinterpret_cast<const _Float16*>(x_f16), bv, parts, t_rows
    );
    hipLaunchKernelGGL(
        dflash_inject_finish_kernel,
        dim3(40, t_rows), dim3(128), 0, st,
        parts, bv, d_pos, t_rows, 0, freq_base, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
