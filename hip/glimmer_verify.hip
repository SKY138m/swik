// Glimmer's pass over a draft: 16 tokens at once.  One kernel for every weight
// product, and the kernels between them, which leave their result as X16 blocks.
#include "kernels.h"

#include <hip/hip_runtime.h>

#include <cfloat>

#include "glimmer_gemm_rows.h"
#include "kv_store.h"
#include "prefetch.h"

namespace {

using namespace glimmer16;

struct Parts {
    SwikGemvPart p[4];
    int32_t count;
};

// Barrier for LDS only; __syncthreads() would also empty the L0 cache.
__device__ __forceinline__ void lds_barrier() {
#if defined(__AMDGCN__) && (defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#endif
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <typename F>
__device__ __forceinline__ float over16(float v, F f) { // of the 16 lanes of a half wave
    #pragma unroll
    for (int d = 8; d > 0; d >>= 1) v = f(v, __shfl_xor(v, d));
    return v;
}

// Blocks sb0 .. sb1 of the 16 rows at `w`.
template <int QT>
__device__ __forceinline__ fp32x8_t tile(const X16* x, const uint8_t* w, int sb0, int sb1, const Luts& lut) {
    constexpr int kBytes = 16 * il_row_bytes(QT);
    swik_prefetch::code_more<48>();
    fp32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto add = [&](const Block<QT>& b) __attribute__((always_inline)) {
        fp32x8_t f = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        eval_block<QT>(b, lut, f);
        const float s[8] = {b.scale[0].x, b.scale[0].y, b.scale[0].z, b.scale[0].w,
                            b.scale[1].x, b.scale[1].y, b.scale[1].z, b.scale[1].w};
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(f[e], s[e], acc[e]);
    };
    // The loads of a block start before the work on the block before it.  Past the
    // end they repeat the last block, so that every register always has a value.
    const auto load = [&](int sb) __attribute__((always_inline)) {
        const int at = sb < sb1 ? sb : sb1 - 1;
        Block<QT> r;
        load_block<QT>(r, w + static_cast<size_t>(at) * kBytes, x + at);
        return r;
    };
    Block<QT> a = load(sb0);
    #pragma unroll 1
    for (int sb = sb0; sb < sb1; sb += 2) {
        const Block<QT> b = load(sb + 1);
        add(a);
        if (sb + 1 >= sb1) break;
        a = load(sb + 2);
        add(b);
    }
    return acc;
}

__device__ __forceinline__ fp32x8_t any_tile(int qt, const X16* x, const uint8_t* w, int sb0, int sb1, const Luts& lut) {
    switch (qt) {
        case SQ_Q8_0: return tile<SQ_Q8_0>(x, w, sb0, sb1, lut);
        case SQ_Q2_0: return tile<SQ_Q2_0>(x, w, sb0, sb1, lut);
        case SQ_Q2_K: return tile<SQ_Q2_K>(x, w, sb0, sb1, lut);
        case SQ_Q3_K: return tile<SQ_Q3_K>(x, w, sb0, sb1, lut);
        case SQ_Q4_K: return tile<SQ_Q4_K>(x, w, sb0, sb1, lut);
        case SQ_IQ2_XS: return tile<SQ_IQ2_XS>(x, w, sb0, sb1, lut);
        case SQ_IQ2_S: return tile<SQ_IQ2_S>(x, w, sb0, sb1, lut);
        case SQ_IQ3_XXS: return tile<SQ_IQ3_XXS>(x, w, sb0, sb1, lut);
        case SQ_IQ3_S: return tile<SQ_IQ3_S>(x, w, sb0, sb1, lut);
        case SQ_IQ4_XS: return tile<SQ_IQ4_XS>(x, w, sb0, sb1, lut);
        case SQ_IQ2_XXS: return tile<SQ_IQ2_XXS>(x, w, sb0, sb1, lut);
        case SQ_RP2_IQ1: return tile<SQ_RP2_IQ1>(x, w, sb0, sb1, lut);
        default: return fp32x8_t{};
    }
}

} // namespace

// Eight waves per workgroup, each with a slice of the columns of 16 rows.  The
// workgroups of one matrix follow those of the matrix before it.
__global__ __launch_bounds__(256) void glimmer_gemm_kernel(
    const X16* __restrict__ x, Parts parts, int32_t k, int32_t slices, uint64_t* progress
) {
    union Shared { Luts lut; float part[8][32][8]; };
    __shared__ Shared s;
    swik_prefetch::code<16>();
    const int rows = 128 / slices; // of a workgroup
    int group = blockIdx.x, m = 0;
    while (m + 1 < parts.count && group >= (parts.p[m].n + rows - 1) / rows) group -= (parts.p[m++].n + rows - 1) / rows;
    const SwikGemvPart p = parts.p[m];
    const int blocks = k >> 8;
    const size_t tile_bytes = static_cast<size_t>(blocks) * 16 * il_row_bytes(p.qt);
    const int tiles = rows >> 4;
    const auto report = [&]() __attribute__((always_inline)) { // the weights up to here are read
        if (threadIdx.x == 0 && progress) {
            __hip_atomic_fetch_max(progress, p.at + (group + 1) * tiles * tile_bytes, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    };
    fill_luts(p.qt, s.lut);
    lds_barrier();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slice = wave & (slices - 1);
    const int t = group * tiles + wave / slices;
    const int row = t * 16 + (lane & 15);
    const bool used = row < p.n;
    fp32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (used) acc = any_tile(p.qt, x, p.w + t * tile_bytes, slice * blocks / slices, (slice + 1) * blocks / slices, s.lut);
    report();
    if (slices > 1) {
        lds_barrier();
        #pragma unroll
        for (int e = 0; e < 8; ++e) s.part[wave][lane][e] = acc[e];
        lds_barrier();
        if (slice != 0) return;
        for (int i = 1; i < slices; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += s.part[wave + i][lane][e];
        }
    }
    if (!used) return;
    #pragma unroll
    for (int e = 0; e < 8; ++e) p.y[static_cast<size_t>((lane >> 4) * 8 + e) * p.n + row] = acc[e];
}

// The best tokens of 16 vectors without reading all of an IQ4_XS output matrix:
// the high two bits of its codes find the tiles of 16 tokens that matter, and
// only those are multiplied in full.
constexpr int kShortTiles = 1024;   // most tiles to multiply in full
constexpr int kShortKeep  = 64;     // most tiles that one vector asks for

// `list`: the number of tiles, the tiles, and for every tile whether it is there.
__global__ __launch_bounds__(256) void glimmer_head_scan_kernel(
    const X16* __restrict__ x, const uint8_t* __restrict__ high, float* __restrict__ best, int32_t* __restrict__ list,
    int32_t tiles, int32_t k, uint64_t* progress, uint64_t at
) {
    __shared__ Luts none;
    swik_prefetch::code<16>();
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, blocks = k >> 8;
    if (t >= tiles) return;
    const size_t tile_bytes = static_cast<size_t>(blocks) * 16 * il_row_bytes(SQ_IQ4_HIGH);
    fp32x8_t acc = tile<SQ_IQ4_HIGH>(x, high + t * tile_bytes, 0, blocks, none);
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_max(progress, at + (t + 8) * tile_bytes, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float v = over16(acc[e], [](float a, float b) { return fmaxf(a, b); });
        if ((lane & 15) == 0) best[((lane >> 4) * 8 + e) * tiles + t] = v;
    }
    if (lane == 0) list[1 + kShortTiles + t] = 0;
    if (lane == 0 && t == 0) list[0] = 0;
}

// One workgroup per vector: its kShortKeep best tiles join the list.
__global__ __launch_bounds__(256) void glimmer_head_pick_kernel(
    const float* __restrict__ best, int32_t* __restrict__ list, int32_t* __restrict__ host_list, int32_t tiles
) {
    constexpr int kBins = 1024;
    __shared__ uint32_t s_bins[kBins];
    __shared__ float s_max[8], s_sum[8];
    swik_prefetch::code<16>();
    const float* v = best + static_cast<size_t>(blockIdx.x) * tiles;
    const int tid = threadIdx.x, wave = tid >> 5;
    const auto scan = [&](auto f) __attribute__((always_inline)) {
        for (int i = tid; i < tiles; i += 256 * 8) {
            float a[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = v[i + j * 256 < tiles ? i + j * 256 : tid];
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (i + j * 256 < tiles) f(i + j * 256, a[j]);
        }
    };
    float most = -FLT_MAX, sum = 0.0f;
    scan([&](int, float a) __attribute__((always_inline)) { most = fmaxf(most, a); sum += a; });
    most = wave_max(most);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor(sum, d);
    for (int i = tid; i < kBins; i += 256) s_bins[i] = 0u;
    if ((tid & 31) == 0) { s_max[wave] = most; s_sum[wave] = sum; }
    lds_barrier();
    sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { most = fmaxf(most, s_max[w]); sum += s_sum[w]; }
    // Bins from the mean to the best.
    const float low = sum / static_cast<float>(tiles), step = kBins / fmaxf(most - low, 1e-6f);
    const auto bin = [&](float a) __attribute__((always_inline)) { return min(kBins - 1, static_cast<int>((a - low) * step)); };
    scan([&](int, float a) __attribute__((always_inline)) { if (a > low) atomicAdd(&s_bins[bin(a)], 1u); });
    lds_barrier();
    if (tid == 0) {
        int b = kBins - 1;
        uint32_t n = s_bins[b];
        while (b > 0 && n + s_bins[b - 1] <= kShortKeep) n += s_bins[--b];
        s_bins[0] = b;
    }
    lds_barrier();
    const int from = static_cast<int>(s_bins[0]);
    int32_t* listed = list + 1 + kShortTiles;
    scan([&](int t, float a) __attribute__((always_inline)) {
        if (a > low && bin(a) >= from && atomicExch(&listed[t], 1) == 0) {
            const int i = atomicAdd(&list[0], 1);
            if (i < kShortTiles) {
                list[1 + i] = t;
                host_list[i] = t;
            }
        }
    });
}

// The listed tiles times the 16 vectors; `y` holds 16 rows of kShortTiles * 16.
__global__ __launch_bounds__(256) void glimmer_head_rows_kernel(
    const X16* __restrict__ x, const uint8_t* __restrict__ w, const int32_t* __restrict__ list, float* __restrict__ y, int32_t k
) {
    __shared__ Luts none;
    swik_prefetch::code<16>();
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, blocks = k >> 8;
    fp32x8_t acc;
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = -FLT_MAX;
    if (i < list[0]) {
        const size_t tile_bytes = static_cast<size_t>(blocks) * 16 * il_row_bytes(SQ_IQ4_XS);
        acc = tile<SQ_IQ4_XS>(x, w + list[1 + i] * tile_bytes, 0, blocks, none);
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) y[((lane >> 4) * 8 + e) * kShortTiles * 16 + i * 16 + (lane & 15)] = acc[e];
}

// The high two bits of the codes of interleaved IQ4_XS tiles of 16 rows and 256 columns.
__global__ __launch_bounds__(256) void glimmer_high_bits_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ high, int32_t blocks) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= blocks) return;
    const uint8_t* src = w + static_cast<size_t>(b) * 16 * il_row_bytes(SQ_IQ4_XS);
    uint8_t* dst = high + static_cast<size_t>(b) * 16 * il_row_bytes(SQ_IQ4_HIGH);
    const auto pack = [](uint32_t a, uint32_t b) { return ((a >> 2) & 0x33333333u) | (b & 0xCCCCCCCCu); };
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        const uint4 p = *reinterpret_cast<const uint4*>(src + 2 * v * 512 + lane * 16);
        const uint4 q = *reinterpret_cast<const uint4*>(src + (2 * v + 1) * 512 + lane * 16);
        *reinterpret_cast<uint4*>(dst + v * 512 + lane * 16) =
            make_uint4(pack(p.x, p.y), pack(p.z, p.w), pack(q.x, q.y), pack(q.z, q.w));
    }
    reinterpret_cast<uint32_t*>(dst + 2 * 512)[lane] = reinterpret_cast<const uint32_t*>(src + 4 * 512)[lane];
}

// One wave per vector and block for each of the kernels below.
// `rows`: the rows of src to take, null for the first 16.
__global__ __launch_bounds__(256) void glimmer_to_x16_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ rows, X16* __restrict__ x, int32_t k
) {
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), blocks = k >> 8, lane = threadIdx.x & 31;
    if (i >= 16 * blocks) return;
    const int t = i / blocks, b = i % blocks;
    const float4* p = reinterpret_cast<const float4*>(src + static_cast<size_t>(rows ? rows[t] : t) * k + b * 256 + lane * 8);
    const float4 v0 = p[0], v1 = p[1];
    const float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    store_x16(x + b, t, v);
}

// mode 0: silu(a) * b, mode 1: a * sigmoid(b)
__global__ __launch_bounds__(256) void glimmer_mul_to_x16_kernel(
    const float* __restrict__ a, const float* __restrict__ b, X16* __restrict__ x, int32_t k, int32_t mode
) {
    swik_prefetch::code<24>();
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), blocks = k >> 8, lane = threadIdx.x & 31;
    if (i >= 16 * blocks) return;
    const int t = i / blocks, blk = i % blocks;
    const size_t off = static_cast<size_t>(t) * k + blk * 256 + lane * 8;
    const float4* pa = reinterpret_cast<const float4*>(a + off);
    const float4* pb = reinterpret_cast<const float4*>(b + off);
    const float4 a0 = pa[0], a1 = pa[1], b0 = pb[0], b1 = pb[1];
    const float va[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float vb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    float v[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = mode == 0 ? va[e] / (1.0f + expf(-va[e])) * vb[e] : va[e] * (1.0f / (1.0f + expf(-vb[e])));
    }
    store_x16(x + blk, t, v);
}

namespace {

typedef _Float16 f16x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fp32x8_t wmma_f16(f16x8_t a, f16x8_t b, fp32x8_t acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#else
    (void)a; (void)b;
    return acc;
#endif
}

// Columns 16 * i + 8 * (lane / 16) .. + 7 of a row of 128, for i = 0 .. 7.
struct Row128 { float4 v[16]; };

__device__ __forceinline__ Row128 load_row(const float* p) {
    Row128 r;
    p += (threadIdx.x >> 4 & 1) * 8;
    #pragma unroll
    for (int i = 0; i < 16; ++i) r.v[i] = *reinterpret_cast<const float4*>(p + (i >> 1) * 16 + (i & 1) * 4);
    return r;
}

__device__ __forceinline__ void store_row(float* p, const Row128& r) {
    p += (threadIdx.x >> 4 & 1) * 8;
    #pragma unroll
    for (int i = 0; i < 16; ++i) *reinterpret_cast<float4*>(p + (i >> 1) * 16 + (i & 1) * 4) = r.v[i];
}

template <int FMT>
struct Format { static constexpr int value = FMT; };

// The Row128 of a row of a KV cache.
template <int FMT>
__device__ __forceinline__ Row128 load_kv(const float* row, const uint16_t* scale) {
    Row128 r;
    if constexpr (FMT == SWIK_KV_F32) {
        row += (threadIdx.x >> 4 & 1) * 8;
        #pragma unroll
        for (int i = 0; i < 16; ++i) r.v[i] = *reinterpret_cast<const float4*>(row + (i >> 1) * 16 + (i & 1) * 4);
    } else {
        constexpr int kBits = FMT == SWIK_KV_Q8 ? 8 : 4;
        const uint2 d2 = *reinterpret_cast<const uint2*>(scale);
        const int from = (threadIdx.x >> 4 & 1) * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { // eight neighbors
            const uint32_t pair = i < 4 ? d2.x : d2.y;
            const float d = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(pair >> (i >> 1 & 1) * 16)));
            const uint32_t* w = reinterpret_cast<const uint32_t*>(row) + (from + i * 16) / (32 / kBits);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto code = [&](int e) __attribute__((always_inline)) -> float {
                    if constexpr (FMT == SWIK_KV_Q8) {
                        return d * static_cast<float>(static_cast<int8_t>(w[j] >> 8 * e));
                    } else {
                        return d * static_cast<float>(static_cast<int>(w[0] >> 4 * (4 * j + e) & 15u) - 8);
                    }
                };
                r.v[2 * i + j] = {code(0), code(1), code(2), code(3)};
            }
        }
    }
    return r;
}

// Stores the same codes as swik_kv_store4.  All lanes of the wave call it.
template <int FMT>
__device__ __forceinline__ void store_kv(float* cache, uint16_t* scale, size_t at, const Row128& r) {
    if constexpr (FMT == SWIK_KV_F32) {
        store_row(cache + at, r);
    } else {
        const int half = threadIdx.x >> 4 & 1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float most = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) most = swik_kv_most(most, r.v[4 * b + i]);
            most = swik_kv_most(most, __shfl_xor(most, 16));
            const _Float16 d = swik_kv_scale<FMT>(most);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                swik_kv_put4<FMT>(cache, at + b * 32 + (i >> 1) * 16 + half * 8 + (i & 1) * 4, r.v[4 * b + i], d);
            }
            if (half == 0) scale[at / 32 + b] = __builtin_bit_cast(uint16_t, d);
        }
    }
}

__device__ __forceinline__ f16x8_t half8(const Row128& r, int i) {
    const float4 a = r.v[2 * i], b = r.v[2 * i + 1];
    return {static_cast<_Float16>(a.x), static_cast<_Float16>(a.y), static_cast<_Float16>(a.z), static_cast<_Float16>(a.w),
            static_cast<_Float16>(b.x), static_cast<_Float16>(b.y), static_cast<_Float16>(b.z), static_cast<_Float16>(b.w)};
}

// RMS norm of a row of 128, then RoPE for `pos` (without it when it is negative)
// on neighbors, or with `halves` on columns 64 apart.
__device__ __forceinline__ void norm_rope(Row128& r, const float* weight, float eps, int pos, float freq_base, bool halves) {
    const Row128 w = load_row(weight);
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float4 a = r.v[i];
        ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss))));
    }
    ss += __shfl_xor(ss, 16);
    const float inv = rsqrtf(ss / 128.0f + eps);
    const int first = (threadIdx.x >> 4 & 1) * 8;
    const float step = log2f(freq_base) * (-1.0f / 128.0f);
    // The sine and cosine instructions take whole turns.
    const auto turns = [&](int i0) __attribute__((always_inline)) -> float {
        const float t = static_cast<float>(pos) * (exp2f(static_cast<float>(i0) * step) * 0.15915494309189535f);
        return t - floorf(t);
    };
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float4 a = r.v[i], b = w.v[i];
        r.v[i] = {a.x * inv * b.x, a.y * inv * b.y, a.z * inv * b.z, a.w * inv * b.w};
    }
    if (pos < 0) return;
    const auto turn = [&](float& x, float& y, int i0) __attribute__((always_inline)) {
        const float t = turns(i0), s = __builtin_amdgcn_sinf(t), c = __builtin_amdgcn_cosf(t), x0 = x;
        x = x0 * c - y * s;
        y = x0 * s + y * c;
    };
    if (halves) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = (i >> 1) * 16 + (i & 1) * 4 + first;
            turn(r.v[i].x, r.v[i + 8].x, 2 * col);
            turn(r.v[i].y, r.v[i + 8].y, 2 * col + 2);
            turn(r.v[i].z, r.v[i + 8].z, 2 * col + 4);
            turn(r.v[i].w, r.v[i + 8].w, 2 * col + 6);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int col = (i >> 1) * 16 + (i & 1) * 4 + first;
            turn(r.v[i].x, r.v[i].y, col);
            turn(r.v[i].z, r.v[i].w, col + 2);
        }
    }
}

constexpr int kSlices = 4;

} // namespace

// All that happens between two weight products of attention, for 16 tokens of a
// draft tree: RMS norm of Q and K, RoPE, the KV cache rows, attention and the
// elementwise sigmoid gate (may be null).  Without depths and masks the tokens
// follow each other, all see each other, and RoPE turns columns 64 apart.  A workgroup does two heads, which are 256 columns;
// four waves share the keys of a head, 16 keys at a time.
template <int FMT, bool RING>
__global__ __launch_bounds__(256) void glimmer_tree_attention_kernel(
    const float* __restrict__ q, const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, float* k_cache, float* v_cache,
    const float* __restrict__ gate, X16* __restrict__ out, const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_depths, const int32_t* __restrict__ d_mask, int32_t n_heads, int32_t n_kv_heads,
    int32_t window, // 0: attend to everything, without RoPE
    float freq_base, float eps, KvLayout kv
) {
    union Shared {
        struct { _Float16 v[128][16], p[16][16]; } wave[8];
        float part[8][8][128];
    };
    __shared__ Shared s;
    __shared__ float s_m[8][16], s_l[8][16];
    swik_prefetch::code<280>();

    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c = lane & 15, half = lane >> 4;
    const int slice = wave % kSlices, h = blockIdx.x * 2 + wave / kSlices;
    const int kv_h = h / (n_heads / n_kv_heads), stride = n_kv_heads * 128;
    const int pos = *d_pos;
    constexpr float scale = 0.08838834764831845f * 1.4426950408889634f;

    const int my_pos = window > 0 ? pos + (d_depths ? d_depths[c] : c) : -1;
    f16x8_t qf[8];
    {
        Row128 r = load_row(q + (c * n_heads + h) * 128);
        norm_rope(r, q_norm, eps, my_pos, freq_base, d_depths == nullptr);
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = half8(r, i);
    }

    // Of tokens 8 * half + e, the first key and the draft tokens each one sees.
    int start[8];
    uint32_t mask[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int t = half * 8 + e;
        start[e] = window > 0 ? max(0, pos + (d_depths ? d_depths[t] + 1 : 16) - window) : 0;
        mask[e]  = d_mask ? static_cast<uint32_t>(d_mask[t]) : 0xFFFFu;
    }

    float m_max[8], l_sum[8];
    fp32x8_t acc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        m_max[e] = -FLT_MAX;
        l_sum[e] = 0.0f;
        acc[e] = fp32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    auto& mine = s.wave[wave];
    // 16 keys at once; sees(e): whether token e of this lane sees the lane's key.
    const auto attend = [&](const Row128& kr, auto fmt, const float* v_row, const uint16_t* v_scale, auto sees) __attribute__((always_inline)) {
        f16x8_t kf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) kf[i] = half8(kr, i);
        asm volatile("" ::: "memory"); // too few registers for the floats of both rows
        const Row128 vr = load_kv<fmt.value>(v_row, v_scale);
        asm volatile("" ::: "memory");
        fp32x8_t sc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) sc = wmma_f16(qf[i], kf[i], sc);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 a = vr.v[i];
            const int d = (i >> 1) * 16 + half * 8 + (i & 1) * 4;
            mine.v[d + 0][c] = static_cast<_Float16>(a.x);
            mine.v[d + 1][c] = static_cast<_Float16>(a.y);
            mine.v[d + 2][c] = static_cast<_Float16>(a.z);
            mine.v[d + 3][c] = static_cast<_Float16>(a.w);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float score = sees(e) ? sc[e] * scale : -FLT_MAX;
            const float m_new = fmaxf(m_max[e], over16(score, [](float a, float b) { return fmaxf(a, b); }));
            const float p     = score == -FLT_MAX ? 0.0f : exp2f(score - m_new);
            const float alpha = m_max[e] == -FLT_MAX ? 0.0f : exp2f(m_max[e] - m_new);
            l_sum[e] = l_sum[e] * alpha + over16(p, [](float a, float b) { return a + b; });
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc[d][e] *= alpha;
            m_max[e] = m_new;
            mine.p[half * 8 + e][c] = static_cast<_Float16>(p);
        }
        asm volatile("" ::: "memory"); // a wave's own LDS accesses stay in order
        const f16x8_t pf = *reinterpret_cast<const f16x8_t*>(&mine.p[c][half * 8]);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            acc[d] = wmma_f16(pf, *reinterpret_cast<const f16x8_t*>(&mine.v[d * 16 + c][half * 8]), acc[d]);
        }
        asm volatile("" ::: "memory");
    };

    if (slice == 0) { // the keys of the draft itself
        Row128 kr = load_row(k_in + c * stride + kv_h * 128);
        const float* v_new = v_in + c * stride + kv_h * 128;
        norm_rope(kr, k_norm, eps, my_pos, freq_base, d_depths == nullptr);
        if (h % (n_heads / n_kv_heads) == 0) {
            const Row128 vr = load_row(v_new);
            const size_t row = static_cast<size_t>(RING ? swik_kv_slot(kv, pos + c) : pos + c) * stride + kv_h * 128;
            store_kv<FMT>(k_cache, kv.k_scale, row, kr);
            store_kv<FMT>(v_cache, kv.v_scale, row, vr);
        }
        attend(kr, Format<SWIK_KV_F32>{}, v_new, nullptr, [&](int e) __attribute__((always_inline)) { return (mask[e] >> c & 1u) != 0; });
    }
    const int begin = window > 0 ? max(0, pos + 1 - window) : 0;
    constexpr int kRound = 16 * kSlices;
    int slot = RING ? swik_kv_slot(kv, begin) : 0; // of the first row of a round
    #pragma unroll 1
    for (int first = begin + slice * 16; first < pos; first += kRound) {
        swik_kv_prefetch<FMT, RING>(k_cache, v_cache, kv, stride, slot, first - slice * 16, pos, kRound, h * kSlices + slice);
        const int at = first + c, last = min(at, pos - 1);
        const size_t row = static_cast<size_t>(RING ? swik_kv_wrap(kv, slot + last - (first - slice * 16)) : last) * stride + kv_h * 128;
        const Row128 kr = load_kv<FMT>(swik_kv_at<FMT>(k_cache, row), kv.k_scale + row / 32);
        attend(kr, Format<FMT>{}, swik_kv_at<FMT>(v_cache, row), kv.v_scale + row / 32, [&](int e) __attribute__((always_inline)) { return at < pos && at >= start[e]; });
        if (RING) slot = swik_kv_wrap(kv, slot + kRound);
    }

    // Join the slices.
    if (c == 0) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_m[wave][half * 8 + e] = m_max[e];
            s_l[wave][half * 8 + e] = l_sum[e];
        }
    }
    lds_barrier();
    float factor[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int w0 = wave - slice, t = half * 8 + e;
        float m = -FLT_MAX, l = 0.0f;
        #pragma unroll
        for (int i = 0; i < kSlices; ++i) m = fmaxf(m, s_m[w0 + i][t]);
        #pragma unroll
        for (int i = 0; i < kSlices; ++i) l += s_l[w0 + i][t] > 0.0f ? s_l[w0 + i][t] * exp2f(s_m[w0 + i][t] - m) : 0.0f;
        factor[e] = l_sum[e] > 0.0f ? exp2f(m_max[e] - m) / l : 0.0f;
    }
    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        if (half == r) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                #pragma unroll
                for (int d = 0; d < 8; ++d) s.part[wave][e][d * 16 + c] = acc[d][e] * factor[e];
            }
        }
        lds_barrier();
        const int t = r * 8 + wave;
        float4 g0 = {}, g1 = {};
        if (gate) {
            const float4* g4 = reinterpret_cast<const float4*>(gate + (t * n_heads + blockIdx.x * 2) * 128 + lane * 8);
            g0 = g4[0];
            g1 = g4[1];
        }
        const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        float v[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < kSlices; ++i) a += s.part[half * kSlices + i][wave][c * 8 + e];
            v[e] = gate ? a * (1.0f / (1.0f + expf(-g[e]))) : a;
        }
        store_x16(out + blockIdx.x, t, v);
        lds_barrier();
    }
}

// Norm and RoPE of 16 keys, and their rows of the KV cache.  One wave per head.
__global__ __launch_bounds__(256) void glimmer_context_kv_kernel(
    const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ k_norm, float* __restrict__ k_cache,
    float* __restrict__ v_cache, const int32_t* __restrict__ d_pos, int32_t n_kv_heads, float freq_base, float eps,
    KvLayout kv
) {
    const int c = threadIdx.x & 15, h = blockIdx.x * 8 + (threadIdx.x >> 5), stride = n_kv_heads * 128;
    if (h >= n_kv_heads) return;
    const int pos = *d_pos + c, from = c * stride + h * 128;
    const size_t to = static_cast<size_t>(swik_kv_slot(kv, pos)) * stride + h * 128;
    Row128 r = load_row(k + from);
    norm_rope(r, k_norm, eps, pos, freq_base, true);
    store_row(k_cache + to, r);
    store_row(v_cache + to, load_row(v + from));
}

// x += rms_norm(delta) * post_weight, then rms_norm(x) * next_weight as X16.
__global__ __launch_bounds__(256) void glimmer_post_norm_x16_kernel(
    float* __restrict__ x, const float* __restrict__ delta, const float* __restrict__ post_weight,
    const float* __restrict__ next_weight, X16* __restrict__ out, int32_t dim, float post_eps, float next_eps
) {
    __shared__ float sums[8];
    swik_prefetch::code<48>();
    const int row = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, blocks = dim >> 8;
    float*       xr = x + static_cast<size_t>(row) * dim;
    const float* dr = delta + static_cast<size_t>(row) * dim;
    const auto total = [&](float v) __attribute__((always_inline)) -> float {
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d);
        if (lane == 0) sums[wave] = v;
        lds_barrier();
        float t = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) t += sums[w];
        lds_barrier();
        return t;
    };
    constexpr int kMost = 4; // blocks of a wave: dim <= 8192
    float dv[kMost][8], v[kMost][8];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMost; ++i) {
        const int b = wave + i * 8;
        const int at = (b < blocks ? b : 0) * 256 + lane * 8;
        const float4* d4 = reinterpret_cast<const float4*>(dr + at);
        const float4* x4 = reinterpret_cast<const float4*>(xr + at);
        *reinterpret_cast<float4*>(&dv[i][0]) = d4[0];
        *reinterpret_cast<float4*>(&dv[i][4]) = d4[1];
        *reinterpret_cast<float4*>(&v[i][0]) = x4[0];
        *reinterpret_cast<float4*>(&v[i][4]) = x4[1];
    }
    #pragma unroll
    for (int i = 0; i < kMost; ++i) {
        float s = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) s = fmaf(dv[i][e], dv[i][e], s);
        sum += (wave + i * 8 < blocks) ? s : 0.0f;
    }
    const float inv_d = rsqrtf(total(sum) / static_cast<float>(dim) + post_eps);
    sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMost; ++i) {
        const int b = wave + i * 8;
        if (b >= blocks) break;
        const int at = b * 256 + lane * 8;
        const float4* w4 = reinterpret_cast<const float4*>(post_weight + at);
        const float4 w0 = w4[0], w1 = w4[1];
        const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[i][e] = fmaf(dv[i][e] * inv_d, w[e], v[i][e]);
            sum = fmaf(v[i][e], v[i][e], sum);
        }
        reinterpret_cast<float4*>(xr + at)[0] = float4{v[i][0], v[i][1], v[i][2], v[i][3]};
        reinterpret_cast<float4*>(xr + at)[1] = float4{v[i][4], v[i][5], v[i][6], v[i][7]};
    }
    const float inv_x = rsqrtf(total(sum) / static_cast<float>(dim) + next_eps);
    #pragma unroll
    for (int i = 0; i < kMost; ++i) {
        const int b = wave + i * 8;
        if (b >= blocks) break;
        const float4* w4 = reinterpret_cast<const float4*>(next_weight + b * 256 + lane * 8);
        const float4 w0 = w4[0], w1 = w4[1];
        const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int e = 0; e < 8; ++e) v[i][e] = v[i][e] * inv_x * w[e];
        store_x16(out + b, row, v[i]);
    }
}

// The drafter's convolution of groups of 16 columns over a token and the one
// before it; the two weights are `base` plus a product of the activations.
struct Conv {
    const float *now, *prev, *delta;
    Conv() = default;
    __device__ __forceinline__ Conv(const float* base, const float* deltas, int side, int row, int dim)
        : now(base + side * 2 * dim), prev(base + (side * 2 + 1) * dim), delta(deltas + row * 1664 + side * 832) {}
    __device__ __forceinline__ void apply(const float* x, int row, int dim, int col, float (&v)[8]) const {
        const float* in = x + static_cast<size_t>(row) * dim + col;
        const float d0 = delta[col >> 4], d1 = delta[416 + (col >> 4)];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 a = reinterpret_cast<const float4*>(in)[i], w = reinterpret_cast<const float4*>(now + col)[i];
            const float4 b = row ? reinterpret_cast<const float4*>(in - dim)[i] : float4{}, u = reinterpret_cast<const float4*>(prev + col)[i];
            v[i * 4 + 0] = fmaf(u.x + d1, b.x, (w.x + d0) * a.x);
            v[i * 4 + 1] = fmaf(u.y + d1, b.y, (w.y + d0) * a.y);
            v[i * 4 + 2] = fmaf(u.z + d1, b.z, (w.z + d0) * a.z);
            v[i * 4 + 3] = fmaf(u.w + d1, b.w, (w.w + d0) * a.w);
        }
    }
};

__global__ __launch_bounds__(256) void glimmer_draft_conv_kernel(
    const float* __restrict__ x, const float* __restrict__ delta, const float* __restrict__ base, X16* __restrict__ out, int32_t dim
) {
    swik_prefetch::code<12>();
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), blocks = dim >> 8, lane = threadIdx.x & 31;
    if (i >= 16 * blocks) return;
    const int t = i / blocks, b = i % blocks;
    float v[8];
    Conv(base, delta, 0, t, dim).apply(x, t, dim, b * 256 + lane * 8, v);
    store_x16(out + b, t, v);
}

// x += conv(branch), then rms_norm(x) * weight, as floats and as X16.  Vector t
// of the result is that of token t + skip.
__global__ __launch_bounds__(256) void glimmer_draft_post_kernel(
    float* __restrict__ x, const float* __restrict__ branch, const float* __restrict__ delta, const float* __restrict__ base,
    const float* __restrict__ weight, float* __restrict__ out_f32, X16* __restrict__ out, int32_t dim, float eps, int32_t skip
) {
    swik_prefetch::code<24>();
    __shared__ float sums[8];
    const int row = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, blocks = dim >> 8;
    const Conv conv(base, delta, 1, row, dim);
    float* xr = x + static_cast<size_t>(row) * dim;
    float sum = 0.0f;
    for (int b = wave; b < blocks; b += 8) {
        float v[8];
        const int col = b * 256 + lane * 8;
        conv.apply(branch, row, dim, col, v);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float4 a = reinterpret_cast<const float4*>(xr + col)[i];
            a = {a.x + v[i * 4], a.y + v[i * 4 + 1], a.z + v[i * 4 + 2], a.w + v[i * 4 + 3]};
            sum = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sum))));
            reinterpret_cast<float4*>(xr + col)[i] = a;
        }
    }
    if (row < skip) return;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor(sum, d);
    if (lane == 0) sums[wave] = sum;
    lds_barrier();
    sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) sum += sums[w];
    const float inv = rsqrtf(sum / static_cast<float>(dim) + eps);
    for (int b = wave; b < blocks; b += 8) {
        float v[8];
        const int col = b * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 a = reinterpret_cast<const float4*>(xr + col)[i], w = reinterpret_cast<const float4*>(weight + col)[i];
            const float4 n = {a.x * inv * w.x, a.y * inv * w.y, a.z * inv * w.z, a.w * inv * w.w};
            if (out_f32) reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(row - skip) * dim + col)[i] = n;
            v[i * 4] = n.x; v[i * 4 + 1] = n.y; v[i * 4 + 2] = n.z; v[i * 4 + 3] = n.w;
        }
        store_x16(out + b, row - skip, v);
    }
}

extern "C" int32_t my_hip_glimmer_draft_conv(
    const float* x, const float* delta, const float* base, void* out, int32_t dim, void* stream
) {
    if (dim != 6656) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_draft_conv_kernel, dim3(dim / 128), dim3(256), 0, static_cast<hipStream_t>(stream), x, delta, base,
        static_cast<X16*>(out), dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_draft_post(
    float* x, const float* branch, const float* delta, const float* base, const float* weight, float* out_f32, void* out,
    int32_t dim, float eps, int32_t skip, void* stream
) {
    if (dim != 6656 || skip < 0 || skip > 15) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_draft_post_kernel, dim3(16), dim3(256), 0, static_cast<hipStream_t>(stream), x, branch, delta, base, weight,
        out_f32, static_cast<X16*>(out), dim, eps, skip
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_gemm_x16(
    const void* x, const SwikGemvPart* parts, int32_t count, int32_t k, int32_t slices, uint64_t* progress, void* stream
) {
    if (count < 1 || count > 4 || k <= 0 || k % 256 != 0 || slices < 1 || slices > 8 || (slices & (slices - 1)) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    Parts a = {};
    a.count = count;
    int groups = 0;
    const int rows = 128 / slices;
    for (int i = 0; i < count; ++i) {
        a.p[i] = parts[i];
        if (!il_supports(a.p[i].qt) || a.p[i].n <= 0 || a.p[i].n % 16 != 0) return static_cast<int32_t>(hipErrorInvalidValue);
        groups += (a.p[i].n + rows - 1) / rows;
    }
    hipLaunchKernelGGL(
        glimmer_gemm_kernel, dim3(groups), dim3(256), 0, static_cast<hipStream_t>(stream),
        static_cast<const X16*>(x), a, k, slices, progress
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_high_bits(const uint8_t* w, uint8_t* high, int32_t n, int32_t k, void* stream) {
    if (n <= 0 || n % 16 != 0 || k <= 0 || k % 256 != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    const int blocks = n / 16 * (k / 256);
    hipLaunchKernelGGL(
        glimmer_high_bits_kernel, dim3((blocks + 7) / 8), dim3(256), 0, static_cast<hipStream_t>(stream), w, high, blocks
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_short_head(
    const void* x, const uint8_t* w, const uint8_t* high, int32_t n, int32_t k, int32_t rows, float* best, int32_t* list,
    int32_t* host_list, float* y, uint64_t* progress, uint64_t at, void* stream
) {
    if (n <= 0 || n % 16 != 0 || k <= 0 || k % 256 != 0 || rows < 1 || rows > 16) return static_cast<int32_t>(hipErrorInvalidValue);
    const X16* v = static_cast<const X16*>(x);
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int tiles = n / 16;
    hipLaunchKernelGGL(glimmer_head_scan_kernel, dim3((tiles + 7) / 8), dim3(256), 0, s, v, high, best, list, tiles, k, progress, at);
    hipLaunchKernelGGL(glimmer_head_pick_kernel, dim3(rows), dim3(256), 0, s, best, list, host_list, tiles);
    hipLaunchKernelGGL(glimmer_head_rows_kernel, dim3(kShortTiles / 8), dim3(256), 0, s, v, w, list, y, k);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_to_x16(const float* src, const int32_t* rows, void* x, int32_t k, void* stream) {
    if (k <= 0 || k % 256 != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_to_x16_kernel, dim3(k / 128), dim3(256), 0, static_cast<hipStream_t>(stream), src, rows, static_cast<X16*>(x), k
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_mul_to_x16(const float* a, const float* b, void* x, int32_t k, int32_t mode, void* stream) {
    if (k <= 0 || k % 256 != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_mul_to_x16_kernel, dim3(k / 128), dim3(256), 0, static_cast<hipStream_t>(stream), a, b, static_cast<X16*>(x), k, mode
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_tree_attention(
    const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm, float* k_cache, float* v_cache,
    const float* gate, void* out, const int32_t* d_pos, const int32_t* d_depths, const int32_t* d_mask, int32_t n_heads,
    int32_t n_kv_heads, int32_t window, float freq_base, float eps, void* stream
) {
    if (n_heads <= 0 || n_kv_heads <= 0 || n_heads % 2 != 0 || n_heads % n_kv_heads != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    SWIK_KV_LAUNCH_ROWS(
        glimmer_tree_attention_kernel, dim3(n_heads / 2), dim3(256), 0, static_cast<hipStream_t>(stream), q, k, v, q_norm,
        k_norm, k_cache, v_cache, gate, static_cast<X16*>(out), d_pos, d_depths, d_mask, n_heads, n_kv_heads, window, freq_base, eps,
        swik_kv_layout
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_context_kv(
    const float* k, const float* v, const float* k_norm, float* k_cache, float* v_cache, const int32_t* d_pos,
    int32_t n_kv_heads, float freq_base, float eps, void* stream
) {
    if (n_kv_heads <= 0 || swik_kv_layout.fmt != SWIK_KV_F32) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_context_kv_kernel, dim3((n_kv_heads + 7) / 8), dim3(256), 0, static_cast<hipStream_t>(stream), k, v, k_norm,
        k_cache, v_cache, d_pos, n_kv_heads, freq_base, eps, swik_kv_layout
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_post_norm_x16(
    float* x, const float* delta, const float* post_weight, const float* next_weight, void* out, int32_t dim, float post_eps,
    float next_eps, void* stream
) {
    if (dim <= 0 || dim % 256 != 0 || dim > 8192) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_post_norm_x16_kernel, dim3(16), dim3(256), 0, static_cast<hipStream_t>(stream), x, delta, post_weight,
        next_weight, static_cast<X16*>(out), dim, post_eps, next_eps
    );
    return static_cast<int32_t>(hipGetLastError());
}
