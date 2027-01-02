// Reference GQA + Sliding Window Attention & per-head Sigmoid Gate kernels (HIP C++).
//
// 1. `my_hip_kv_cache_write_f32`: appends current token's K, V into KV cache at `pos`.
// 2. `my_hip_attention_step_f32`: single-token GQA attention using online softmax
//    (1 block per query head, 1 thread per head_dim element). Handles arbitrary
//    sequence lengths and optional SWA window (`swa_window > 0`).
// 3. `my_hip_sigmoid_head_gate_f32`: applies LFM3 per-head sigmoid gate in-place.

#include "kernels.h"
#include "kv_store.h"

#include <float.h>
#include <hip/hip_runtime.h>

#include "prefetch.h"
#include <math.h>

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

thread_local KvLayout swik_kv_layout = {nullptr, nullptr, SWIK_KV_F32, 0};

namespace {

__global__ void kv_cache_write_f32_kernel(
    const float* __restrict__   k_in,
    const float* __restrict__   v_in,
    float* __restrict__         k_cache,
    float* __restrict__         v_cache,
    int32_t                     pos_arg,
    const int32_t* __restrict__ d_pos, // nullable
    int32_t                     kv_dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) {
        return;
    }
    const int pos = d_pos ? *d_pos : pos_arg;
    const size_t offset = static_cast<size_t>(pos) * kv_dim + i;
    k_cache[offset] = k_in[i];
    v_cache[offset] = v_in[i];
}

__device__ __forceinline__ float wave32_allreduce_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

// RDNA VALU permlane reduction for calls where all 32 lanes are active.
// Same xor-16/8/4/2/1 sum order as wave32_allreduce_sum, but avoids the
// ds_bpermute LDS round trips.
__device__ __forceinline__ float permlane16_xor(float v, int lo, int hi) {
    int r = __builtin_amdgcn_permlane16(0, __float_as_int(v), lo, hi, true, true);
    return __int_as_float(r);
}

__device__ __forceinline__ float permlane_xor16(float v) {
    int r = __builtin_amdgcn_permlanex16(
        0, __float_as_int(v), 0x76543210, static_cast<int>(0xfedcba98), true, true);
    return __int_as_float(r);
}

__device__ __forceinline__ float wave32_allreduce_sum_permlane(float v) {
    v += permlane_xor16(v);
    v += permlane16_xor(v, static_cast<int>(0xfedcba98), 0x76543210);
    v += permlane16_xor(v, 0x32107654, static_cast<int>(0xba98fedc));
    v += permlane16_xor(v, 0x54761032, static_cast<int>(0xdcfe98ba));
    v += permlane16_xor(v, 0x67452301, static_cast<int>(0xefcdab89));
    return v;
}

// Fast wave32 float4 attention for head_dim == 128 (32 lanes x 4 floats = 128).
// Zero shared memory and zero __syncthreads() per KV step.
// 4 waves (128 threads) per block -> 4 heads processed per block.
constexpr int kAttnWavesPerBlock = 4;

__global__ void attention_batch_wave32_d128_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const float* __restrict__ gate_logits, // nullable
    float* __restrict__       out,
    int32_t                   pos_start,
    int32_t                   m,
    int32_t                   n_heads,
    int32_t                   n_kv_heads,
    int32_t                   swa_window
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int h       = blockIdx.x * kAttnWavesPerBlock + wave_id;
    const int tok     = blockIdx.y;
    if (h >= n_heads || tok >= m) {
        return;
    }

    const int pos       = pos_start + tok;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * 128;
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    int start_pos = 0;
    if (swa_window > 0 && pos >= swa_window) {
        start_pos = pos - swa_window + 1;
    }

    const size_t q_off = (static_cast<size_t>(tok) * n_heads + h) * 128 + lane * 4;
    const float4 q4    = *reinterpret_cast<const float4*>(q + q_off);

    float  m_max = -FLT_MAX;
    float  l_sum = 0.0f;
    float4 acc   = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_pos = start_pos; k_pos <= pos; ++k_pos) {
        const size_t kv_off =
            static_cast<size_t>(k_pos) * kv_stride + static_cast<size_t>(kv_h) * 128 + lane * 4;
        const float4 k4 = *reinterpret_cast<const float4*>(k_cache + kv_off);
        float dot = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
        dot = wave32_allreduce_sum(dot);

        const float score = dot * scale_log2;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - m_new);
        const float p     = exp2f(score - m_new);

        const float4 v4 = *reinterpret_cast<const float4*>(v_cache + kv_off);
        l_sum = l_sum * alpha + p;
        acc.x = fmaf(p, v4.x, acc.x * alpha);
        acc.y = fmaf(p, v4.y, acc.y * alpha);
        acc.z = fmaf(p, v4.z, acc.z * alpha);
        acc.w = fmaf(p, v4.w, acc.w * alpha);
        m_max = m_new;
    }

    float factor = 1.0f / l_sum;
    if (gate_logits != nullptr) {
        const float g = gate_logits[static_cast<size_t>(tok) * n_heads + h];
        factor *= 1.0f / (1.0f + __expf(-g));
    }
    float4 out4 = {acc.x * factor, acc.y * factor, acc.z * factor, acc.w * factor};
    *reinterpret_cast<float4*>(out + q_off) = out4;
}

// Fast Q4-tiled wave32 float4 prefill attention for head_dim == 128 + optional fused sigmoid gate.
// Each wave32 processes 4 consecutive Q tokens for 1 head, loading K and V ONCE per k_pos
// (4x K/V reuse in registers x 4 GQA heads in L1 = 16x K/V reuse) and using hardware exp2f.
template <int FMT, bool RING>
__global__ __launch_bounds__(128) void attention_batch_q4_d128_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const float* __restrict__ gate_logits, // nullable
    float* __restrict__       out,
    int32_t                   pos_start,
    int32_t                   m,
    int32_t                   n_heads,
    int32_t                   n_kv_heads,
    int32_t                   swa_window,
    KvLayout                  kv
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int h       = blockIdx.x * kAttnWavesPerBlock + wave_id;
    const int tok0    = blockIdx.y * 4;
    if (h >= n_heads || tok0 >= m) {
        return;
    }

    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * 128;
    // scale * log2(e) so exp2f(dot * scale_log2) == exp(dot * scale)
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q4[4];
    int    pos_t[4];
    int    start_t[4];
    float  m_max[4];
    float  l_sum[4];
    float4 acc[4];

    const int n_tok = (tok0 + 4 <= m) ? 4 : (m - tok0);
    int k_begin = pos_start + tok0 + n_tok - 1;
    int k_end   = pos_start + tok0 + n_tok - 1;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        m_max[i] = -FLT_MAX;
        l_sum[i] = 0.0f;
        acc[i]   = {0.0f, 0.0f, 0.0f, 0.0f};
        if (i < n_tok) {
            const int tok = tok0 + i;
            const int pos = pos_start + tok;
            pos_t[i] = pos;
            int sp = 0;
            if (swa_window > 0 && pos >= swa_window) {
                sp = pos - swa_window + 1;
            }
            start_t[i] = sp;
            if (sp < k_begin) k_begin = sp;
            const size_t q_off = (static_cast<size_t>(tok) * n_heads + h) * 128 + lane * 4;
            q4[i] = *reinterpret_cast<const float4*>(q + q_off);
        } else {
            pos_t[i]   = -1;
            start_t[i] = 0x7fffffff;
            q4[i]      = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    for (int k_pos = k_begin; k_pos <= k_end; ++k_pos) {
        const size_t kv_off = static_cast<size_t>(RING ? swik_kv_slot(kv, k_pos) : k_pos) * kv_stride
            + static_cast<size_t>(kv_h) * 128 + lane * 4;
        const float4 k4 = swik_kv_load4<FMT>(k_cache, kv.k_scale, kv_off);
        const float4 v4 = swik_kv_load4<FMT>(v_cache, kv.v_scale, kv_off);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (k_pos >= start_t[i] && k_pos <= pos_t[i]) {
                float dot = fmaf(q4[i].x, k4.x, fmaf(q4[i].y, k4.y, fmaf(q4[i].z, k4.z, q4[i].w * k4.w)));
                dot = wave32_allreduce_sum(dot);
                const float score = dot * scale_log2;
                const float m_new = fmaxf(m_max[i], score);
                const float alpha = (m_max[i] == -FLT_MAX) ? 0.0f : exp2f(m_max[i] - m_new);
                const float p     = exp2f(score - m_new);
                l_sum[i] = l_sum[i] * alpha + p;
                acc[i].x = fmaf(p, v4.x, acc[i].x * alpha);
                acc[i].y = fmaf(p, v4.y, acc[i].y * alpha);
                acc[i].z = fmaf(p, v4.z, acc[i].z * alpha);
                acc[i].w = fmaf(p, v4.w, acc[i].w * alpha);
                m_max[i] = m_new;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < n_tok) {
            const int tok = tok0 + i;
            float factor = 1.0f / l_sum[i];
            if (gate_logits != nullptr) {
                const float g = gate_logits[static_cast<size_t>(tok) * n_heads + h];
                factor *= 1.0f / (1.0f + __expf(-g));
            }
            const size_t q_off = (static_cast<size_t>(tok) * n_heads + h) * 128 + lane * 4;
            *reinterpret_cast<float4*>(out + q_off) = float4{
                acc[i].x * factor, acc[i].y * factor, acc[i].z * factor, acc[i].w * factor
            };
        }
    }
}

// ============================================================================
// RDNA4 (gfx12) WMMA FlashAttention-2 Prefill Kernel (head_dim == 128)
//   - Br = 64 Q-tokens/WG (4 waves x 16 Q-tokens/wave), Bc = 32 KV-tokens/step.
//   - Q[16, 128] stays in registers (32 VGPRs/lane); K[32, 128], V^T[128, 32],
//     and P[64, 32] live in 24 KB LDS.
//   - Uses v_wmma_f32_16x16x16_f16 for both S = Q @ K^T and O += P @ V.
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__)
typedef _Float16 attn_fp16x8_t __attribute__((ext_vector_type(8)));
typedef float    attn_fp32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float halfwave16_allreduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ float halfwave16_allreduce_sum(float v) {
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

template <int FMT, bool RING>
__global__ __launch_bounds__(128, 2) void attention_batch_wmma_d128_gfx12_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const float* __restrict__ gate_logits, // nullable
    float* __restrict__       out,
    int32_t                   pos_start_arg,
    const int32_t* __restrict__ d_pos,     // nullable
    int32_t                   m,
    int32_t                   n_heads,
    int32_t                   n_kv_heads,
    int32_t                   swa_window,
    KvLayout                  kv
) {
    const int32_t pos_start = d_pos ? *d_pos : pos_start_arg;
    const int h      = blockIdx.x;
    const int tok0   = blockIdx.y * 64;
    if (h >= n_heads || tok0 >= m) return;

    const int tid     = threadIdx.x; // 0..127
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;    // 0..3
    const int idx16   = lane & 15;   // 0..15
    const int half16  = lane >> 4;   // 0..1

    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * 128;
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    __shared__ _Float16 s_k[32][128 + 8];
    __shared__ _Float16 s_vt[128][32 + 8];
    __shared__ _Float16 s_p[64][32 + 8];

    // Load this wave's 16 Q-tokens into registers: q_frag[kd] holds Q[wave_tok + idx16, kd*16 + half16*8 .. +7]
    attn_fp16x8_t q_frag[8];
    const int q_tok_load = tok0 + wave_id * 16 + idx16;
    if (q_tok_load < m) {
        const float* qp = q + (static_cast<size_t>(q_tok_load) * n_heads + h) * 128;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int d_off = kd * 16 + half16 * 8;
            const float4 v0 = *reinterpret_cast<const float4*>(qp + d_off);
            const float4 v1 = *reinterpret_cast<const float4*>(qp + d_off + 4);
            q_frag[kd] = {
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
        }
    } else {
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            q_frag[kd] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    // Per-row softmax state for this half-wave's 8 rows (row_e = tok0 + wave_id*16 + half16*8 + e)
    float m_max[8];
    float l_sum[8];
    int   pos_e[8];
    int   start_e[8];
    attn_fp32x8_t o_acc[8];

    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        o_acc[d] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        m_max[e] = -FLT_MAX;
        l_sum[e] = 0.0f;
        const int tok = tok0 + wave_id * 16 + half16 * 8 + e;
        if (tok < m) {
            const int p = pos_start + tok;
            pos_e[e] = p;
            start_e[e] = (swa_window > 0 && p >= swa_window) ? (p - swa_window + 1) : 0;
        } else {
            pos_e[e] = -1;
            start_e[e] = 0x7fffffff;
        }
    }

    const int n_tok_wg = (tok0 + 64 <= m) ? 64 : (m - tok0);
    const int k_end = pos_start + tok0 + n_tok_wg - 1;
    int k_begin = 0;
    if (swa_window > 0) {
        const int first_pos = pos_start + tok0;
        k_begin = (first_pos >= swa_window) ? (first_pos - swa_window + 1) : 0;
    }

    // Cooperative K & V loading mapping: 128 threads load 32 KV rows x 128 dims = 4096 floats (8 float4s/thread)
    const int kv_row_t = tid >> 2;      // 0..31
    const int kv_col_t = (tid & 3) * 32; // 0, 32, 64, 96

    for (int k_tile = k_begin; k_tile <= k_end; k_tile += 32) {
        const int kv_pos = k_tile + kv_row_t;
        if (kv_pos <= k_end) {
            const size_t base = static_cast<size_t>(RING ? swik_kv_slot(kv, kv_pos) : kv_pos) * kv_stride
                + static_cast<size_t>(kv_h) * 128 + kv_col_t;
            #pragma unroll
            for (int c = 0; c < 32; c += 4) {
                const float4 kf = swik_kv_load4<FMT>(k_cache, kv.k_scale, base + c);
                s_k[kv_row_t][kv_col_t + c + 0] = static_cast<_Float16>(kf.x);
                s_k[kv_row_t][kv_col_t + c + 1] = static_cast<_Float16>(kf.y);
                s_k[kv_row_t][kv_col_t + c + 2] = static_cast<_Float16>(kf.z);
                s_k[kv_row_t][kv_col_t + c + 3] = static_cast<_Float16>(kf.w);

                const float4 vf = swik_kv_load4<FMT>(v_cache, kv.v_scale, base + c);
                s_vt[kv_col_t + c + 0][kv_row_t] = static_cast<_Float16>(vf.x);
                s_vt[kv_col_t + c + 1][kv_row_t] = static_cast<_Float16>(vf.y);
                s_vt[kv_col_t + c + 2][kv_row_t] = static_cast<_Float16>(vf.z);
                s_vt[kv_col_t + c + 3][kv_row_t] = static_cast<_Float16>(vf.w);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 32; ++c) {
                s_k[kv_row_t][kv_col_t + c] = static_cast<_Float16>(0.0f);
                s_vt[kv_col_t + c][kv_row_t] = static_cast<_Float16>(0.0f);
            }
        }
        LDS_BARRIER();

        // 1. S = Q @ K^T -> [16, 32] (two 16x16 tiles)
        attn_fp32x8_t s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        attn_fp32x8_t s1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int k_off = kd * 16 + half16 * 8;
            const attn_fp16x8_t k0 = *reinterpret_cast<const attn_fp16x8_t*>(&s_k[idx16][k_off]);
            const attn_fp16x8_t k1 = *reinterpret_cast<const attn_fp16x8_t*>(&s_k[16 + idx16][k_off]);
#if defined(__gfx1200__) || defined(__gfx1201__)
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_frag[kd], k0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_frag[kd], k1, s1);
#endif
        }

        // 2. Online softmax + write P[16, 32] (fp16) to s_p
        const int kv_p0 = k_tile + idx16;
        const int kv_p1 = k_tile + 16 + idx16;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const bool v0 = (kv_p0 >= start_e[e] && kv_p0 <= pos_e[e]);
            const bool v1 = (kv_p1 >= start_e[e] && kv_p1 <= pos_e[e]);
            const float sc0 = v0 ? (s0[e] * scale_log2) : -FLT_MAX;
            const float sc1 = v1 ? (s1[e] * scale_log2) : -FLT_MAX;
            const float rmax = halfwave16_allreduce_max(fmaxf(sc0, sc1));
            const float m_new = fmaxf(m_max[e], rmax);
            float p0 = 0.0f, p1 = 0.0f;
            if (m_new > -FLT_MAX) {
                const float alpha = (m_max[e] == -FLT_MAX) ? 0.0f : exp2f(m_max[e] - m_new);
                p0 = v0 ? exp2f(sc0 - m_new) : 0.0f;
                p1 = v1 ? exp2f(sc1 - m_new) : 0.0f;
                const float rsum = halfwave16_allreduce_sum(p0 + p1);
                l_sum[e] = l_sum[e] * alpha + rsum;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        o_acc[d][e] *= alpha;
                    }
                }
                m_max[e] = m_new;
            }
            const int p_row = wave_id * 16 + half16 * 8 + e;
            s_p[p_row][idx16]      = static_cast<_Float16>(p0);
            s_p[p_row][16 + idx16] = static_cast<_Float16>(p1);
        }
        __builtin_amdgcn_wave_barrier();

        // 3. O += P @ V -> [16, 128] (8 tiles of 16 along D, 2 K-steps of 16 along Bc=32)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + half16 * 8;
            const attn_fp16x8_t pf = *reinterpret_cast<const attn_fp16x8_t*>(&s_p[wave_id * 16 + idx16][k_off]);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                const attn_fp16x8_t vf = *reinterpret_cast<const attn_fp16x8_t*>(&s_vt[d * 16 + idx16][k_off]);
#if defined(__gfx1200__) || defined(__gfx1201__)
                o_acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, o_acc[d]);
#endif
            }
        }

        LDS_BARRIER();
    }

    // Epilogue: normalize by 1 / l_sum and store Out[m, n_heads, 128]
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int tok = tok0 + wave_id * 16 + half16 * 8 + e;
        if (tok < m) {
            float factor = (l_sum[e] > 0.0f) ? (1.0f / l_sum[e]) : 0.0f;
            if (gate_logits != nullptr) {
                const float g = gate_logits[static_cast<size_t>(tok) * n_heads + h];
                factor *= 1.0f / (1.0f + __expf(-g));
            }
            float* op = out + (static_cast<size_t>(tok) * n_heads + h) * 128;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                op[d * 16 + idx16] = o_acc[d][e] * factor;
            }
        }
    }
}
#endif

// Decode (M == 1) 4-wave Split-K attention for head_dim == 128 + optional fused sigmoid gate.
//   - 1 block per query head (16 blocks), 4 waves (128 threads) split k_pos in stride-4.
//   - Single __syncthreads() at the end merges the 4 partial online-softmax states.
constexpr int kDecodeSplitWaves = 4;

__global__ void attention_decode_splitk_d128_kernel(
    const float* __restrict__   q,
    const float* __restrict__   k_cache,
    const float* __restrict__   v_cache,
    const float* __restrict__   gate_logits, // nullable
    float* __restrict__         out,
    int32_t                     pos_arg,
    const int32_t* __restrict__ d_pos,       // nullable; overrides pos_arg when non-null
    int32_t                     n_heads,
    int32_t                     n_kv_heads,
    int32_t                     swa_window
) {
    const int pos     = d_pos ? *d_pos : pos_arg;
    const int h       = blockIdx.x;
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5; // 0..3
    if (h >= n_heads) {
        return;
    }

    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * 128;
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    int start_pos = 0;
    if (swa_window > 0 && pos >= swa_window) {
        start_pos = pos - swa_window + 1;
    }

    const size_t q_off = static_cast<size_t>(h) * 128 + lane * 4;
    const float4 q4    = *reinterpret_cast<const float4*>(q + q_off);

    float  m_max = -FLT_MAX;
    float  l_sum = 0.0f;
    float4 acc   = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_pos = start_pos + wave_id; k_pos <= pos; k_pos += kDecodeSplitWaves) {
        const size_t kv_off =
            static_cast<size_t>(k_pos) * kv_stride + static_cast<size_t>(kv_h) * 128 + lane * 4;
        const float4 k4 = *reinterpret_cast<const float4*>(k_cache + kv_off);
        float dot = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
        dot = wave32_allreduce_sum(dot);

        const float score = dot * scale_log2;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - m_new);
        const float p     = exp2f(score - m_new);

        const float4 v4 = *reinterpret_cast<const float4*>(v_cache + kv_off);
        l_sum = l_sum * alpha + p;
        acc.x = fmaf(p, v4.x, acc.x * alpha);
        acc.y = fmaf(p, v4.y, acc.y * alpha);
        acc.z = fmaf(p, v4.z, acc.z * alpha);
        acc.w = fmaf(p, v4.w, acc.w * alpha);
        m_max = m_new;
    }

    __shared__ float  s_m[kDecodeSplitWaves];
    __shared__ float  s_l[kDecodeSplitWaves];
    __shared__ float4 s_acc[kDecodeSplitWaves][32];

    if (lane == 0) {
        s_m[wave_id] = m_max;
        s_l[wave_id] = l_sum;
    }
    s_acc[wave_id][lane] = acc;
    LDS_BARRIER();

    if (wave_id == 0) {
        float g_m = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < kDecodeSplitWaves; ++w) {
            if (s_l[w] > 0.0f) {
                g_m = fmaxf(g_m, s_m[w]);
            }
        }
        float  g_l = 0.0f;
        float4 g_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < kDecodeSplitWaves; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_m);
                g_l += s_l[w] * scale_w;
                const float4 aw = s_acc[w][lane];
                g_acc.x = fmaf(aw.x, scale_w, g_acc.x);
                g_acc.y = fmaf(aw.y, scale_w, g_acc.y);
                g_acc.z = fmaf(aw.z, scale_w, g_acc.z);
                g_acc.w = fmaf(aw.w, scale_w, g_acc.w);
            }
        }
        float factor = 1.0f / g_l;
        if (gate_logits != nullptr) {
            factor *= 1.0f / (1.0f + __expf(-gate_logits[h]));
        }
        float4 out4 = {g_acc.x * factor, g_acc.y * factor, g_acc.z * factor, g_acc.w * factor};
        *reinterpret_cast<float4*>(out + q_off) = out4;
    }
}

struct AttnQ81Block {
    float   d;
    float   s;
    int32_t q[8];
};

__device__ __forceinline__ float attn_wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ int32_t attn_wave32_sum_i32(int32_t v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

// Glimmer decode (M == 1), all that happens between two weight products: RMS
// norm of Q and K, RoPE, the KV cache row, 4-wave split-K attention and the
// elementwise sigmoid gate -> Q8_1.
template <int FMT, bool RING>
__global__ __launch_bounds__(128) void glimmer_attention_decode_d128_kernel(
    const float* __restrict__   q,
    const float* __restrict__   k_in,
    const float* __restrict__   v_in,
    const float* __restrict__   q_norm,
    const float* __restrict__   k_norm,
    float*                      k_cache,
    float*                      v_cache,
    const float* __restrict__   elem_gate,
    AttnQ81Block* __restrict__  out_q8_1,
    const int32_t* __restrict__ d_pos,
    int32_t                     n_heads,
    int32_t                     n_kv_heads,
    int32_t                     swa_window, // 0: attend to everything, without RoPE
    float                       freq_base,
    float                       eps,
    KvLayout                    kv
) {
    swik_prefetch::code<100>();
    const int pos     = *d_pos;
    const int h       = blockIdx.x;
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5; // 0..3

    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * 128;
    const size_t q_off  = static_cast<size_t>(h) * 128 + lane * 4;
    const size_t kv_row = static_cast<size_t>(kv_h) * 128 + lane * 4;
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    // Two waves norm and rotate Q, two do the K row of this position.
    const float4 v_new = *reinterpret_cast<const float4*>(v_in + kv_row);
    __shared__ float s_w[4];
    __shared__ float s_qk[256];
    {
        const bool   is_q = wave_id < 2;
        const int    i0   = 2 * (threadIdx.x & 63);
        const float2 in   = *reinterpret_cast<const float2*>(is_q ? q + h * 128 + i0 : k_in + kv_h * 128 + i0);
        const float2 nw   = *reinterpret_cast<const float2*>((is_q ? q_norm : k_norm) + i0);
        float x0 = in.x, x1 = in.y;
        const float ss = wave32_allreduce_sum_permlane(fmaf(x0, x0, x1 * x1));
        if (lane == 0) s_w[wave_id] = ss;
        LDS_BARRIER();
        const int   w   = is_q ? 0 : 2;
        const float inv = rsqrtf((s_w[w] + s_w[w + 1]) / 128.0f + eps);
        x0 = x0 * inv * nw.x;
        x1 = x1 * inv * nw.y;
        if (swa_window > 0) {
            const float freq  = powf(freq_base, -static_cast<float>(i0) / 128.0f);
            const float theta = static_cast<float>(pos) * freq;
            float s_val, c_val;
            sincosf(theta, &s_val, &c_val);
            const float r0 = x0 * c_val - x1 * s_val;
            const float r1 = x0 * s_val + x1 * c_val;
            x0 = r0;
            x1 = r1;
        }
        s_qk[(is_q ? 0 : 128) + i0]     = x0;
        s_qk[(is_q ? 0 : 128) + i0 + 1] = x1;
        LDS_BARRIER();
    }
    const float4 q4    = *reinterpret_cast<const float4*>(s_qk + lane * 4);
    const float4 k_new = *reinterpret_cast<const float4*>(s_qk + 128 + lane * 4);
    if (wave_id == 0 && h % gqa_ratio == 0) {
        const size_t off = static_cast<size_t>(RING ? swik_kv_slot(kv, pos) : pos) * kv_stride + kv_row;
        swik_kv_store4<FMT>(k_cache, kv.k_scale, off, k_new);
        swik_kv_store4<FMT>(v_cache, kv.v_scale, off, v_new);
    }

    int start_pos = 0;
    if (swa_window > 0 && pos >= swa_window) {
        start_pos = pos - swa_window + 1;
    }

    float  m_max = -FLT_MAX;
    float  l_sum = 0.0f;
    float4 acc   = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto dot_q = [&](const float4& k4) __attribute__((always_inline)) {
        return fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
    };
    const auto add = [&](float dot, const float4& v4, bool used) __attribute__((always_inline)) {
        const float score = dot * scale_log2;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - m_new);
        const float p     = exp2f(score - m_new);
        const float  l = l_sum * alpha + p;
        const float4 a = {fmaf(p, v4.x, acc.x * alpha), fmaf(p, v4.y, acc.y * alpha),
                          fmaf(p, v4.z, acc.z * alpha), fmaf(p, v4.w, acc.w * alpha)};
        l_sum = used ? l : l_sum;
        acc.x = used ? a.x : acc.x;
        acc.y = used ? a.y : acc.y;
        acc.z = used ? a.z : acc.z;
        acc.w = used ? a.w : acc.w;
        m_max = used ? m_new : m_max;
    };

    // Read and score kAhead rows of K and V at once: one row at a time spends
    // most of the time waiting, for VRAM and then for each step of the sums.
    constexpr int kAhead = 16, kRound = kAhead * kDecodeSplitWaves;
    int slot = RING ? swik_kv_slot(kv, start_pos) : start_pos; // of the first row of a round
    for (int first = start_pos + wave_id; first < pos; first += kRound) {
        // The rows of the next round: every wave asks for its share of them.
        swik_kv_prefetch<FMT, RING>(
            k_cache, v_cache, kv, kv_stride, slot, first - wave_id, pos, kRound, h * kDecodeSplitWaves + wave_id);
        float4 ks[kAhead], vs[kAhead];
        #pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            const int    k_pos  = min(first + j * kDecodeSplitWaves, pos - 1);
            const int    at     = RING ? swik_kv_wrap(kv, slot + k_pos - (first - wave_id)) : k_pos;
            const size_t kv_off = static_cast<size_t>(at) * kv_stride + kv_row;
            ks[j] = swik_kv_load4<FMT>(k_cache, kv.k_scale, kv_off);
            vs[j] = swik_kv_load4<FMT>(v_cache, kv.v_scale, kv_off);
        }
        float dot[kAhead];
        #pragma unroll
        for (int j = 0; j < kAhead; ++j) dot[j] = dot_q(ks[j]);
        #pragma unroll
        for (int j = 0; j < kAhead; ++j) dot[j] = wave32_allreduce_sum_permlane(dot[j]);
        #pragma unroll
        for (int j = 0; j < kAhead; ++j) add(dot[j], vs[j], first + j * kDecodeSplitWaves < pos);
        slot = RING ? swik_kv_wrap(kv, slot + kRound) : slot + kRound;
    }
    if ((pos - start_pos) % kDecodeSplitWaves == wave_id) {
        add(wave32_allreduce_sum_permlane(dot_q(k_new)), v_new, true);
    }

    __shared__ float  s_m[kDecodeSplitWaves];
    __shared__ float  s_l[kDecodeSplitWaves];
    __shared__ float4 s_acc[kDecodeSplitWaves][32];
    __shared__ float  s_out[128];

    if (lane == 0) {
        s_m[wave_id] = m_max;
        s_l[wave_id] = l_sum;
    }
    s_acc[wave_id][lane] = acc;
    LDS_BARRIER();

    if (wave_id == 0) {
        float g_m = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < kDecodeSplitWaves; ++w) {
            if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
        }
        float  g_l = 0.0f;
        float4 g_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < kDecodeSplitWaves; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_m);
                g_l += s_l[w] * scale_w;
                const float4 aw = s_acc[w][lane];
                g_acc.x = fmaf(aw.x, scale_w, g_acc.x);
                g_acc.y = fmaf(aw.y, scale_w, g_acc.y);
                g_acc.z = fmaf(aw.z, scale_w, g_acc.z);
                g_acc.w = fmaf(aw.w, scale_w, g_acc.w);
            }
        }
        const float factor = 1.0f / g_l;
        const float4 g4 = *reinterpret_cast<const float4*>(elem_gate + q_off);
        const int base = lane * 4;
        s_out[base + 0] = (g_acc.x * factor) * (1.0f / (1.0f + expf(-g4.x)));
        s_out[base + 1] = (g_acc.y * factor) * (1.0f / (1.0f + expf(-g4.y)));
        s_out[base + 2] = (g_acc.z * factor) * (1.0f / (1.0f + expf(-g4.z)));
        s_out[base + 3] = (g_acc.w * factor) * (1.0f / (1.0f + expf(-g4.w)));
    }
    LDS_BARRIER();

    const float v = s_out[wave_id * 32 + lane];
    const float amax = attn_wave32_max(fabsf(v));
    const float d  = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t qi = static_cast<int32_t>(rintf(v * id));
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    const int32_t qsum = attn_wave32_sum_i32(qi);
    const uint32_t b0 = static_cast<uint32_t>(qi) & 0xFFu;
    const uint32_t b1 = static_cast<uint32_t>(__shfl_down(qi, 1)) & 0xFFu;
    const uint32_t b2 = static_cast<uint32_t>(__shfl_down(qi, 2)) & 0xFFu;
    const uint32_t b3 = static_cast<uint32_t>(__shfl_down(qi, 3)) & 0xFFu;
    AttnQ81Block* dst = &out_q8_1[h * 4 + wave_id];
    if ((lane & 3) == 0) {
        dst->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        dst->d = d;
        dst->s = d * static_cast<float>(qsum);
    }
}

__global__ void attention_step_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__       out,
    int32_t                   pos,
    int32_t                   n_heads,
    int32_t                   n_kv_heads,
    int32_t                   head_dim,
    int32_t                   swa_window
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= n_heads || d >= head_dim) {
        return;
    }

    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * head_dim;
    const float scale   = 1.0f / sqrtf(static_cast<float>(head_dim));

    int start_pos = 0;
    if (swa_window > 0 && pos >= swa_window) {
        start_pos = pos - swa_window + 1;
    }

    const float q_val = q[static_cast<size_t>(h) * head_dim + d];

    // Online softmax state (one pass over [start_pos ..= pos]).
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    __shared__ float smem[256];

    for (int k_pos = start_pos; k_pos <= pos; ++k_pos) {
        const size_t kv_base = static_cast<size_t>(k_pos) * kv_stride + static_cast<size_t>(kv_h) * head_dim;
        smem[d] = q_val * k_cache[kv_base + d];
        __syncthreads();

        // Reduce dot product across head_dim (power-of-two, e.g. 128).
        for (int stride = head_dim >> 1; stride > 0; stride >>= 1) {
            if (d < stride) {
                smem[d] += smem[d + stride];
            }
            __syncthreads();
        }

        const float score = smem[0] * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        const float p     = expf(score - m_new);

        l_sum = l_sum * alpha + p;
        acc   = acc * alpha + p * v_cache[kv_base + d];
        m_max = m_new;
        __syncthreads();
    }

    out[static_cast<size_t>(h) * head_dim + d] = acc / l_sum;
}

__global__ void sigmoid_head_gate_f32_kernel(
    float* __restrict__       attn_out,
    const float* __restrict__ gate_logits,
    int32_t                   n_heads,
    int32_t                   head_dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_heads * head_dim;
    if (idx >= total) {
        return;
    }
    const int h = idx / head_dim;
    const float g = 1.0f / (1.0f + expf(-gate_logits[h]));
    attn_out[idx] *= g;
}

__global__ void kv_cache_write_batch_f32_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__       k_cache,
    float* __restrict__       v_cache,
    int32_t                   pos_start_arg,
    const int32_t* __restrict__ d_pos, // nullable
    int32_t                   m,
    int32_t                   kv_dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= kv_dim || t >= m) {
        return;
    }
    const int pos_start = d_pos ? *d_pos : pos_start_arg;
    const size_t src_off = static_cast<size_t>(t) * kv_dim + i;
    const size_t dst_off = static_cast<size_t>(pos_start + t) * kv_dim + i;
    k_cache[dst_off] = k_in[src_off];
    v_cache[dst_off] = v_in[src_off];
}

__global__ void attention_batch_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__       out,
    int32_t                   pos_start,
    int32_t                   m,
    int32_t                   n_heads,
    int32_t                   n_kv_heads,
    int32_t                   head_dim,
    int32_t                   swa_window
) {
    const int h   = blockIdx.x;
    const int tok = blockIdx.y;
    const int d   = threadIdx.x;
    if (h >= n_heads || tok >= m || d >= head_dim) {
        return;
    }

    const int pos       = pos_start + tok;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * head_dim;
    const float scale   = 1.0f / sqrtf(static_cast<float>(head_dim));

    int start_pos = 0;
    if (swa_window > 0 && pos >= swa_window) {
        start_pos = pos - swa_window + 1;
    }

    const size_t q_off = (static_cast<size_t>(tok) * n_heads + h) * head_dim + d;
    const float q_val  = q[q_off];

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    __shared__ float smem[256];

    for (int k_pos = start_pos; k_pos <= pos; ++k_pos) {
        const size_t kv_base = static_cast<size_t>(k_pos) * kv_stride + static_cast<size_t>(kv_h) * head_dim;
        smem[d] = q_val * k_cache[kv_base + d];
        __syncthreads();

        for (int stride = head_dim >> 1; stride > 0; stride >>= 1) {
            if (d < stride) {
                smem[d] += smem[d + stride];
            }
            __syncthreads();
        }

        const float score = smem[0] * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        const float p     = expf(score - m_new);

        l_sum = l_sum * alpha + p;
        acc   = acc * alpha + p * v_cache[kv_base + d];
        m_max = m_new;
        __syncthreads();
    }

    out[q_off] = acc / l_sum;
}

__global__ void sigmoid_head_gate_batch_f32_kernel(
    float* __restrict__       attn_out,
    const float* __restrict__ gate_logits,
    int32_t                   m,
    int32_t                   n_heads,
    int32_t                   head_dim
) {
    const int q_dim = n_heads * head_dim;
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok   = blockIdx.y;
    if (idx >= q_dim || tok >= m) {
        return;
    }
    const int h   = idx / head_dim;
    const float g = 1.0f / (1.0f + expf(-gate_logits[static_cast<size_t>(tok) * n_heads + h]));
    attn_out[static_cast<size_t>(tok) * q_dim + idx] *= g;
}

// `kv_cache_write_batch` for ring and quantized layouts: one wave32 per head.
template <int FMT>
__global__ __launch_bounds__(32) void kv_store_batch_kernel(
    const float* __restrict__   k_in,
    const float* __restrict__   v_in,
    float* __restrict__         k_cache,
    float* __restrict__         v_cache,
    int32_t                     pos_start_arg,
    const int32_t* __restrict__ d_pos, // nullable
    int32_t                     m,
    int32_t                     kv_dim,
    KvLayout                    kv
) {
    const int lane = threadIdx.x;
    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    if (t >= m || h * 128 >= kv_dim) {
        return;
    }
    const int pos = (d_pos ? *d_pos : pos_start_arg) + t;
    const size_t src = static_cast<size_t>(t) * kv_dim + h * 128 + lane * 4;
    const size_t dst = static_cast<size_t>(swik_kv_slot(kv, pos)) * kv_dim + h * 128 + lane * 4;
    swik_kv_store4<FMT>(k_cache, kv.k_scale, dst, *reinterpret_cast<const float4*>(k_in + src));
    swik_kv_store4<FMT>(v_cache, kv.v_scale, dst, *reinterpret_cast<const float4*>(v_in + src));
}

} // namespace

extern "C" {

void my_hip_set_kv_layout(uint16_t* k_scale, uint16_t* v_scale, int32_t fmt, int32_t cap) {
    swik_kv_layout = {k_scale, v_scale, fmt, cap};
}

int32_t my_hip_kv_cache_write_f32(
    const float* k_in,
    const float* v_in,
    float*       k_cache,
    float*       v_cache,
    int32_t      pos,
    int32_t      kv_dim,
    void*        stream
) {
    if (pos < 0 || kv_dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((kv_dim + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        kv_cache_write_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        k_in, v_in, k_cache, v_cache, pos, nullptr, kv_dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_kv_cache_write_dev_f32(
    const float*   k_in,
    const float*   v_in,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    int32_t        kv_dim,
    void*          stream
) {
    if (!d_pos || kv_dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((kv_dim + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        kv_cache_write_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        k_in, v_in, k_cache, v_cache, 0, d_pos, kv_dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_attention_step_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float*       out,
    int32_t      pos,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
) {
    if (pos < 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256 || (head_dim & (head_dim - 1)) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (head_dim == 128) {
        const dim3 block(kDecodeSplitWaves * 32);
        const dim3 grid(n_heads);
        hipLaunchKernelGGL(
            attention_decode_splitk_d128_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            q, k_cache, v_cache, nullptr, out, pos, nullptr, n_heads, n_kv_heads, swa_window
        );
    } else {
        const dim3 grid(n_heads);
        const dim3 block(head_dim);
        hipLaunchKernelGGL(
            attention_step_f32_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            q, k_cache, v_cache, out, pos, n_heads, n_kv_heads, head_dim, swa_window
        );
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_sigmoid_head_gate_f32(
    float*       attn_out,
    const float* gate_logits,
    int32_t      n_heads,
    int32_t      head_dim,
    void*        stream
) {
    if (n_heads <= 0 || head_dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int total = n_heads * head_dim;
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((total + block_size - 1) / block_size);
    hipLaunchKernelGGL(
        sigmoid_head_gate_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        attn_out, gate_logits, n_heads, head_dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_kv_cache_write_batch_f32(
    const float* k_in,
    const float* v_in,
    float*       k_cache,
    float*       v_cache,
    int32_t      pos_start,
    int32_t      m,
    int32_t      kv_dim,
    void*        stream
) {
    if (pos_start < 0 || m <= 0 || kv_dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (swik_kv_layout.fmt != SWIK_KV_F32 || swik_kv_layout.cap > 0) {
        if ((kv_dim & 127) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
        SWIK_KV_LAUNCH(kv_store_batch_kernel,
            dim3(kv_dim / 128, m), dim3(32), 0, static_cast<hipStream_t>(stream),
            k_in, v_in, k_cache, v_cache, pos_start, nullptr, m, kv_dim, swik_kv_layout
        );
        return static_cast<int32_t>(hipGetLastError());
    }
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((kv_dim + block_size - 1) / block_size, m);
    hipLaunchKernelGGL(
        kv_cache_write_batch_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        k_in, v_in, k_cache, v_cache, pos_start, nullptr, m, kv_dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_kv_cache_write_batch_dev_f32(
    const float*   k_in,
    const float*   v_in,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        kv_dim,
    void*          stream
) {
    if (!d_pos || m <= 0 || kv_dim <= 0) return static_cast<int32_t>(hipErrorInvalidValue);
    if (swik_kv_layout.fmt != SWIK_KV_F32 || swik_kv_layout.cap > 0) {
        if ((kv_dim & 127) != 0) return static_cast<int32_t>(hipErrorInvalidValue);
        SWIK_KV_LAUNCH(kv_store_batch_kernel,
            dim3(kv_dim / 128, m), dim3(32), 0, static_cast<hipStream_t>(stream),
            k_in, v_in, k_cache, v_cache, 0, d_pos, m, kv_dim, swik_kv_layout
        );
        return static_cast<int32_t>(hipGetLastError());
    }
    const dim3 block(256);
    const dim3 grid((kv_dim + 255) / 256, m);
    hipLaunchKernelGGL(
        kv_cache_write_batch_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        k_in, v_in, k_cache, v_cache, 0, d_pos, m, kv_dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_attention_batch_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float*       out,
    int32_t      pos_start,
    int32_t      m,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
) {
    if (pos_start < 0 || m <= 0 || n_heads <= 0 || n_kv_heads <= 0 ||
        (n_heads % n_kv_heads) != 0 || head_dim <= 0 || head_dim > 256 ||
        (head_dim & (head_dim - 1)) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (head_dim == 128) {
#if defined(__HIP_PLATFORM_AMD__)
        if (m >= 16) {
            const dim3 block(128);
            const dim3 grid(n_heads, (m + 63) / 64);
            SWIK_KV_LAUNCH_ROWS(attention_batch_wmma_d128_gfx12_kernel,
                grid, block, 0, static_cast<hipStream_t>(stream),
                q, k_cache, v_cache, nullptr, out, pos_start, nullptr, m, n_heads, n_kv_heads, swa_window,
                swik_kv_layout
            );
            return static_cast<int32_t>(hipGetLastError());
        }
#endif
        const dim3 block(kAttnWavesPerBlock * 32);
        const dim3 grid((n_heads + kAttnWavesPerBlock - 1) / kAttnWavesPerBlock, (m + 3) / 4);
        SWIK_KV_LAUNCH_ROWS(attention_batch_q4_d128_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            q, k_cache, v_cache, nullptr, out, pos_start, m, n_heads, n_kv_heads, swa_window,
            swik_kv_layout
        );
    } else {
        const dim3 grid(n_heads, m);
        const dim3 block(head_dim);
        hipLaunchKernelGGL(
            attention_batch_f32_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            q, k_cache, v_cache, out, pos_start, m, n_heads, n_kv_heads, head_dim, swa_window
        );
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_sigmoid_head_gate_batch_f32(
    float*       attn_out,
    const float* gate_logits,
    int32_t      m,
    int32_t      n_heads,
    int32_t      head_dim,
    void*        stream
) {
    if (m <= 0 || n_heads <= 0 || head_dim <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int q_dim = n_heads * head_dim;
    const int block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((q_dim + block_size - 1) / block_size, m);
    hipLaunchKernelGGL(
        sigmoid_head_gate_batch_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        attn_out, gate_logits, m, n_heads, head_dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_attention_step_gated_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const float* gate_logits,
    float*       out,
    int32_t      pos,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
) {
    if (pos < 0 || head_dim != 128 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(kDecodeSplitWaves * 32);
    const dim3 grid(n_heads);
    hipLaunchKernelGGL(
        attention_decode_splitk_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_cache, v_cache, gate_logits, out, pos, nullptr, n_heads, n_kv_heads, swa_window
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_attention_step_gated_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    const float*   gate_logits,
    float*         out,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
) {
    if (!d_pos || head_dim != 128 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(kDecodeSplitWaves * 32);
    const dim3 grid(n_heads);
    hipLaunchKernelGGL(
        attention_decode_splitk_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_cache, v_cache, gate_logits, out, 0, d_pos, n_heads, n_kv_heads, swa_window
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_attention_step_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
) {
    return my_hip_attention_step_gated_dev_f32(
        q, k_cache, v_cache, nullptr, out, d_pos, n_heads, n_kv_heads, head_dim, swa_window, stream
    );
}

int32_t my_hip_attention_batch_gated_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const float* gate_logits,
    float*       out,
    int32_t      pos_start,
    int32_t      m,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
) {
    if (pos_start < 0 || m <= 0 || head_dim != 128 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(kAttnWavesPerBlock * 32);
    const dim3 grid((n_heads + kAttnWavesPerBlock - 1) / kAttnWavesPerBlock, m);
    hipLaunchKernelGGL(
        attention_batch_wave32_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_cache, v_cache, gate_logits, out, pos_start, m, n_heads, n_kv_heads, swa_window
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_glimmer_attention_decode_q8_1_f32(
    const float*   q,
    const float*   k_in,
    const float*   v_in,
    const float*   q_norm,
    const float*   k_norm,
    float*         k_cache,
    float*         v_cache,
    const float*   elem_gate,
    uint8_t*       out_q8_1,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    float          freq_base,
    float          eps,
    void*          stream
) {
    if (head_dim != 128 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    SWIK_KV_LAUNCH_ROWS(glimmer_attention_decode_d128_kernel,
        dim3(n_heads), dim3(kDecodeSplitWaves * 32), 0, static_cast<hipStream_t>(stream),
        q, k_in, v_in, q_norm, k_norm, k_cache, v_cache, elem_gate, reinterpret_cast<AttnQ81Block*>(out_q8_1),
        d_pos, n_heads, n_kv_heads, swa_window, freq_base, eps,
        swik_kv_layout
    );
    return static_cast<int32_t>(hipGetLastError());
}

// Non-causal DFlash-2 GQA attention (head_dim == 128, attends over [start_pos .. kv_len - 1]).
__global__ __launch_bounds__(128) void attention_dflash_d128_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__       out,
    int32_t                   kv_len_arg,
    const int32_t* __restrict__ d_pos, // nullable; when set, kv_len = *d_pos + m
    int32_t                   m,
    int32_t                   n_heads,
    int32_t                   n_kv_heads,
    int32_t                   swa_window
) {
    const int kv_len  = d_pos ? (*d_pos + m) : kv_len_arg;
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int h       = blockIdx.x * 4 + wave_id;
    const int tok     = blockIdx.y;
    if (h >= n_heads || tok >= m) return;

    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * 128;
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    int start_pos = 0;
    if (swa_window > 0 && kv_len > swa_window) {
        start_pos = kv_len - swa_window;
    }

    const size_t q_off = (static_cast<size_t>(tok) * n_heads + h) * 128 + lane * 4;
    const float4 q4    = *reinterpret_cast<const float4*>(q + q_off);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float4 acc  = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_pos = start_pos; k_pos < kv_len; ++k_pos) {
        const size_t kv_off = static_cast<size_t>(k_pos) * kv_stride + static_cast<size_t>(kv_h) * 128 + lane * 4;
        const float4 k4 = *reinterpret_cast<const float4*>(k_cache + kv_off);
        float dot = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
        dot = wave32_allreduce_sum(dot);
        const float score = dot * scale_log2;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - m_new);
        const float p     = exp2f(score - m_new);
        const float4 v4   = *reinterpret_cast<const float4*>(v_cache + kv_off);
        l_sum = l_sum * alpha + p;
        acc.x = fmaf(p, v4.x, acc.x * alpha);
        acc.y = fmaf(p, v4.y, acc.y * alpha);
        acc.z = fmaf(p, v4.z, acc.z * alpha);
        acc.w = fmaf(p, v4.w, acc.w * alpha);
        m_max = m_new;
    }

    const float factor = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    *reinterpret_cast<float4*>(out + q_off) = float4{
        acc.x * factor, acc.y * factor, acc.z * factor, acc.w * factor
    };
}

// K/V write for a DFlash-2 cache that may be a ring: position `p` lives in slot
// `p & ring_mask` (ring_mask == INT32_MAX for a linear cache).
__global__ void dflash_ring_write_f32_kernel(
    const float* __restrict__   k_in,
    const float* __restrict__   v_in,
    float* __restrict__         k_cache,
    float* __restrict__         v_cache,
    int32_t                     pos_start_arg,
    const int32_t* __restrict__ d_pos, // nullable
    int32_t                     m,
    int32_t                     kv_dim,
    int32_t                     ring_mask
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= kv_dim || t >= m) return;
    const int slot = ((d_pos ? *d_pos : pos_start_arg) + t) & ring_mask;
    const size_t src_off = static_cast<size_t>(t) * kv_dim + i;
    const size_t dst_off = static_cast<size_t>(slot) * kv_dim + i;
    k_cache[dst_off] = k_in[src_off];
    v_cache[dst_off] = v_in[src_off];
}

// Causal DFlash-2 GQA attention (head_dim == 128).  Block row `tok` sits at
// position `block_pos + tok` and sees the keys (q_pos - window, q_pos]; with
// window == 0 it sees every key up to q_pos.  The same 4 waves per workgroup as
// the non-causal kernel, but each row has its own key range.
__global__ __launch_bounds__(128) void attention_dflash_causal_d128_kernel(
    const float* __restrict__   q,
    const float* __restrict__   k_cache,
    const float* __restrict__   v_cache,
    float* __restrict__         out,
    int32_t                     block_pos_arg,
    const int32_t* __restrict__ d_pos, // nullable
    int32_t                     m,
    int32_t                     n_heads,
    int32_t                     n_kv_heads,
    int32_t                     window,
    int32_t                     ring_mask
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int h       = blockIdx.x * 4 + wave_id;
    const int tok     = blockIdx.y;
    if (h >= n_heads || tok >= m) return;

    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = h / gqa_ratio;
    const int kv_stride = n_kv_heads * 128;
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const int end = (d_pos ? *d_pos : block_pos_arg) + tok + 1;
    const int start = (window > 0 && end > window) ? end - window : 0;

    const size_t q_off = (static_cast<size_t>(tok) * n_heads + h) * 128 + lane * 4;
    const float4 q4    = *reinterpret_cast<const float4*>(q + q_off);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float4 acc  = {0.0f, 0.0f, 0.0f, 0.0f};

    // Four keys are loaded together so the loads overlap.
    constexpr int STEP = 4;
    for (int base = start; base < end; base += STEP) {
        float4 k4[STEP];
        float4 v4[STEP];
        #pragma unroll
        for (int c = 0; c < STEP; ++c) {
            if (base + c >= end) continue;
            const size_t kv_off = static_cast<size_t>((base + c) & ring_mask) * kv_stride
                + static_cast<size_t>(kv_h) * 128 + lane * 4;
            k4[c] = *reinterpret_cast<const float4*>(k_cache + kv_off);
            v4[c] = *reinterpret_cast<const float4*>(v_cache + kv_off);
        }
        #pragma unroll
        for (int c = 0; c < STEP; ++c) {
            if (base + c >= end) continue;
            float dot = fmaf(q4.x, k4[c].x, fmaf(q4.y, k4[c].y, fmaf(q4.z, k4[c].z, q4.w * k4[c].w)));
            dot = wave32_allreduce_sum(dot);
            const float score = dot * scale_log2;
            const float m_new = fmaxf(m_max, score);
            const float alpha = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - m_new);
            const float p     = exp2f(score - m_new);
            l_sum = l_sum * alpha + p;
            acc.x = fmaf(p, v4[c].x, acc.x * alpha);
            acc.y = fmaf(p, v4[c].y, acc.y * alpha);
            acc.z = fmaf(p, v4[c].z, acc.z * alpha);
            acc.w = fmaf(p, v4[c].w, acc.w * alpha);
            m_max = m_new;
        }
    }

    const float factor = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    *reinterpret_cast<float4*>(out + q_off) = float4{
        acc.x * factor, acc.y * factor, acc.z * factor, acc.w * factor
    };
}

int32_t my_hip_attention_batch_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
) {
    if (!d_pos || m < 16 || head_dim != 128 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(n_heads, (m + 63) / 64);
    SWIK_KV_LAUNCH_ROWS(attention_batch_wmma_d128_gfx12_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_cache, v_cache, nullptr, out, 0, d_pos, m, n_heads, n_kv_heads, swa_window,
        swik_kv_layout
    );
    return static_cast<int32_t>(hipGetLastError());
}

struct TreePath16 {
    int32_t idx[16];
};

// Tree-masked GQA FlashAttention (head_dim == 128, m <= 16, GQA-shared KV in LDS).
// Each WG (256 threads = 8 waves) handles 8 Q-heads sharing the SAME kv_h, cutting KV bandwidth 8x!
extern "C++" {
template <int FMT>
__global__ __launch_bounds__(256) void attention_tree_d128_kernel(
    const float* __restrict__   q,
    const float* __restrict__   k_cache,
    const float* __restrict__   v_cache,
    float* __restrict__         out,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_depths,
    const int32_t* __restrict__ d_tree_mask,
    int32_t                     m,
    int32_t                     n_heads,
    int32_t                     n_kv_heads,
    int32_t                     swa_window,
    KvLayout                    kv
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5; // 0..7 -> 8 Q-heads sharing 1 KV head
    const int h       = blockIdx.x * 8 + wave_id;
    const int tok     = blockIdx.y;
    if (tok >= m) return;

    const int pos_start = *d_pos;
    const int depth     = d_depths[tok];
    const uint32_t mask = static_cast<uint32_t>(d_tree_mask[tok]);
    const int q_pos     = pos_start + depth;

    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_h      = (blockIdx.x * 8) / gqa_ratio;
    const int kv_stride = n_kv_heads * 128;
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    int start_pos = 0;
    if (swa_window > 0 && q_pos + 1 > swa_window) {
        start_pos = q_pos + 1 - swa_window;
    }

    const bool valid_h = (h < n_heads);
    const size_t q_off = (static_cast<size_t>(tok) * n_heads + (valid_h ? h : 0)) * 128 + lane * 4;
    const float4 q4    = valid_h ? *reinterpret_cast<const float4*>(q + q_off) : float4{0, 0, 0, 0};

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float4 acc  = {0.0f, 0.0f, 0.0f, 0.0f};

    // Load a larger KV chunk into LDS: each of the 8 waves loads several
    // positions, then all 8 Q-head waves share them. This cuts the
    // __syncthreads() count by 4x compared with the old 8-position tile.
    constexpr int KCHUNK = 32;
    __shared__ float s_k[KCHUNK][128];
    __shared__ float s_v[KCHUNK][128];

    auto process_chunk = [&](int n_valid) {
        LDS_BARRIER();
        if (valid_h) {
            #pragma unroll
            for (int c = 0; c < KCHUNK; ++c) {
                if (c >= n_valid) break;
                const float4 k4 = *reinterpret_cast<const float4*>(&s_k[c][lane * 4]);
                float dot = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
                dot = wave32_allreduce_sum_permlane(dot);
                const float score = dot * scale_log2;
                const float m_new = fmaxf(m_max, score);
                const float alpha = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - m_new);
                const float p     = exp2f(score - m_new);
                const float4 v4   = *reinterpret_cast<const float4*>(&s_v[c][lane * 4]);
                l_sum = l_sum * alpha + p;
                acc.x = fmaf(p, v4.x, acc.x * alpha);
                acc.y = fmaf(p, v4.y, acc.y * alpha);
                acc.z = fmaf(p, v4.z, acc.z * alpha);
                acc.w = fmaf(p, v4.w, acc.w * alpha);
                m_max = m_new;
            }
        }
        LDS_BARRIER();
    };

    // 1. Prefix KV [start_pos .. pos_start) in tiles of KCHUNK
    for (int base = start_pos; base < pos_start; base += KCHUNK) {
        const int n_valid = min(KCHUNK, pos_start - base);
        #pragma unroll
        for (int j = 0; j < KCHUNK; j += 8) {
            const int kp = base + j + wave_id;
            if (kp < pos_start) {
                const size_t kv_off = static_cast<size_t>(swik_kv_slot(kv, kp)) * kv_stride + static_cast<size_t>(kv_h) * 128 + lane * 4;
                *reinterpret_cast<float4*>(&s_k[j + wave_id][lane * 4]) = swik_kv_load4<FMT>(k_cache, kv.k_scale, kv_off);
                *reinterpret_cast<float4*>(&s_v[j + wave_id][lane * 4]) = swik_kv_load4<FMT>(v_cache, kv.v_scale, kv_off);
            }
        }
        process_chunk(n_valid);
    }

    // 2. In-batch ancestor KV (at most 16 positions, filtered by mask)
    int anc[16];
    int n_anc = 0;
    for (int j = 0; j < m; ++j) {
        if ((mask >> j) & 1u) {
            anc[n_anc++] = pos_start + j;
        }
    }
    for (int base = 0; base < n_anc; base += KCHUNK) {
        const int n_valid = min(KCHUNK, n_anc - base);
        #pragma unroll
        for (int j = 0; j < KCHUNK; j += 8) {
            const int ai = base + j + wave_id;
            if (j + wave_id < n_valid) {
                const int kp = anc[ai];
                const size_t kv_off = static_cast<size_t>(swik_kv_slot(kv, kp)) * kv_stride + static_cast<size_t>(kv_h) * 128 + lane * 4;
                *reinterpret_cast<float4*>(&s_k[j + wave_id][lane * 4]) = swik_kv_load4<FMT>(k_cache, kv.k_scale, kv_off);
                *reinterpret_cast<float4*>(&s_v[j + wave_id][lane * 4]) = swik_kv_load4<FMT>(v_cache, kv.v_scale, kv_off);
            }
        }
        process_chunk(n_valid);
    }

    if (valid_h) {
        const float factor = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        *reinterpret_cast<float4*>(out + q_off) = float4{
            acc.x * factor, acc.y * factor, acc.z * factor, acc.w * factor
        };
    }
}
} // extern "C++"

// One row of the grid per cache.
__global__ __launch_bounds__(256) void compact_kv_rows_f32_kernel(
    float* const* __restrict__ caches,
    int32_t                    pos_start,
    TreePath16                 path,
    int32_t                    n_keep,
    int32_t                    kv_dim
) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= kv_dim) return;
    float* c = caches[blockIdx.y] + static_cast<size_t>(pos_start) * kv_dim + i;
    for (int k = 1; k < n_keep; ++k) {
        const int src = path.idx[k];
        if (src != k) *reinterpret_cast<float4*>(c + k * kv_dim) = *reinterpret_cast<const float4*>(c + src * kv_dim);
    }
}

// The same for caches that are rings or quantized; the codes move as they are.
__global__ __launch_bounds__(256) void compact_kv_layout_kernel(
    const SwikKvRows* __restrict__ caches,
    int32_t                        pos_start,
    TreePath16                     path,
    int32_t                        n_keep,
    int32_t                        kv_dim
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const SwikKvRows c = caches[blockIdx.y];
    const int scales = c.scale ? kv_dim / 32 : 0;
    const auto slot = [&](int k) { return static_cast<size_t>(c.cap > 0 ? (pos_start + k) % c.cap : pos_start + k); };
    for (int k = 1; k < n_keep; ++k) {
        const int src = path.idx[k];
        if (src == k) continue;
        const size_t d = slot(k), f = slot(src);
        if (i < c.words) c.data[d * c.words + i] = c.data[f * c.words + i];
        if (i < scales) c.scale[d * scales + i] = c.scale[f * scales + i];
    }
}

__global__ __launch_bounds__(256) void compact_rows_f32_kernel(
    float* __restrict__ buf,
    TreePath16          path,
    int32_t             n_keep,
    int32_t             row_len
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= row_len) return;
    for (int k = 1; k < n_keep; ++k) {
        const int src = path.idx[k];
        if (src != k) {
            buf[static_cast<size_t>(k) * row_len + i] = buf[static_cast<size_t>(src) * row_len + i];
        }
    }
}

int32_t my_hip_attention_tree_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    const int32_t* d_pos,
    const int32_t* d_depths,
    const int32_t* d_tree_mask,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
) {
    if (!d_pos || !d_depths || !d_tree_mask || m <= 0 || m > 16 || head_dim != 128 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((n_heads + 7) / 8, m);
    SWIK_KV_LAUNCH(attention_tree_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_cache, v_cache, out, d_pos, d_depths, d_tree_mask, m, n_heads, n_kv_heads, swa_window,
        swik_kv_layout
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_compact_kv_rows_f32(
    float* const*  caches,
    int32_t        n_caches,
    int32_t        pos_start,
    const int32_t* host_src_idx,
    int32_t        n_keep,
    int32_t        kv_dim,
    void*          stream
) {
    if (!host_src_idx || n_keep <= 1 || n_keep > 16 || kv_dim <= 0 || kv_dim % 4 != 0 || n_caches <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    TreePath16 p = {};
    for (int k = 0; k < n_keep; ++k) p.idx[k] = host_src_idx[k];
    hipLaunchKernelGGL(
        compact_kv_rows_f32_kernel,
        dim3((kv_dim + 1023) / 1024, n_caches), dim3(256), 0, static_cast<hipStream_t>(stream),
        caches, pos_start, p, n_keep, kv_dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_compact_kv_layout(
    const SwikKvRows* caches,
    int32_t           n_caches,
    int32_t           pos_start,
    const int32_t*    host_src_idx,
    int32_t           n_keep,
    int32_t           kv_dim,
    void*             stream
) {
    if (!host_src_idx || n_keep <= 1 || n_keep > 16 || kv_dim <= 0 || kv_dim % 128 != 0 || n_caches <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    TreePath16 p = {};
    for (int k = 0; k < n_keep; ++k) p.idx[k] = host_src_idx[k];
    hipLaunchKernelGGL(
        compact_kv_layout_kernel,
        dim3((kv_dim + 255) / 256, n_caches), dim3(256), 0, static_cast<hipStream_t>(stream),
        caches, pos_start, p, n_keep, kv_dim
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_compact_rows_f32(
    float*         buf,
    const int32_t* host_src_idx,
    int32_t        n_keep,
    int32_t        row_len,
    void*          stream
) {
    if (!host_src_idx || n_keep <= 1 || n_keep > 16 || row_len <= 0) return static_cast<int32_t>(hipSuccess);
    TreePath16 p = {};
    for (int k = 0; k < n_keep; ++k) p.idx[k] = host_src_idx[k];
    hipLaunchKernelGGL(
        compact_rows_f32_kernel,
        dim3((row_len + 255) / 256), dim3(256), 0, static_cast<hipStream_t>(stream),
        buf, p, n_keep, row_len
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_attention_dflash_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float*       out,
    int32_t      kv_len,
    int32_t      m,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
) {
    if (kv_len <= 0 || m <= 0 || head_dim != 128) return static_cast<int32_t>(hipErrorInvalidValue);
    const dim3 block(128);
    const dim3 grid((n_heads + 3) / 4, m);
    hipLaunchKernelGGL(
        attention_dflash_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_cache, v_cache, out, kv_len, nullptr, m, n_heads, n_kv_heads, swa_window
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_attention_dflash_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
) {
    if (!d_pos || m <= 0 || head_dim != 128) return static_cast<int32_t>(hipErrorInvalidValue);
    const dim3 block(128);
    const dim3 grid((n_heads + 3) / 4, m);
    hipLaunchKernelGGL(
        attention_dflash_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_cache, v_cache, out, 0, d_pos, m, n_heads, n_kv_heads, swa_window
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_ring_write_f32(
    const float*   k_in,
    const float*   v_in,
    float*         k_cache,
    float*         v_cache,
    int32_t        pos_start,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        kv_dim,
    int32_t        ring_mask,
    void*          stream
) {
    if (pos_start < 0 || m <= 0 || kv_dim <= 0 || ring_mask <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((kv_dim + 255) / 256, m);
    hipLaunchKernelGGL(
        dflash_ring_write_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        k_in, v_in, k_cache, v_cache, pos_start, d_pos, m, kv_dim, ring_mask
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_attention_dflash_causal_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    int32_t        block_pos,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        window,
    int32_t        ring_mask,
    void*          stream
) {
    if (block_pos < 0 || m <= 0 || head_dim != 128 || n_heads <= 0 || n_kv_heads <= 0 ||
        (n_heads % n_kv_heads) != 0 || ring_mask <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid((n_heads + 3) / 4, m);
    hipLaunchKernelGGL(
        attention_dflash_causal_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_cache, v_cache, out, block_pos, d_pos, m, n_heads, n_kv_heads, window, ring_mask
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
