// Reference NeoX Rotary Position Embedding kernel for RDNA4 (HIP C++).
//
// In-place rotation on `x` with shape [M, n_heads, head_dim]:
//   - Token m in [0, M) uses position `pos = pos_start + m`.
//   - Rotates pairs (i, i + n_dims/2) for i in [0, n_dims/2).
//   - Optional `freq_factors` (length n_dims/2) divides theta_i (LFM3 partial RoPE).
//   - Channels [n_dims, head_dim) are left untouched.

#include "kernels.h"
#include "kv_store.h"

#include <hip/hip_runtime.h>
#include <math.h>

namespace {

__global__ void rope_neox_f32_kernel(
    float* __restrict__       x,
    const float* __restrict__ freq_factors, // nullable
    int32_t                   m,
    int32_t                   n_heads,
    int32_t                   head_dim,
    int32_t                   n_dims,
    int32_t                   pos_start,
    const int32_t* __restrict__ d_pos,      // nullable
    float                     freq_base
) {
    const int half = n_dims >> 1;
    const int i    = threadIdx.x; // pair index in [0, half)
    const int h    = blockIdx.x;  // head index in [0, n_heads)
    const int tok  = blockIdx.y;  // token index in [0, m)

    if (i >= half || h >= n_heads || tok >= m) {
        return;
    }

    const int p0            = d_pos ? *d_pos : pos_start;
    const float pos         = static_cast<float>(p0 + tok);
    const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(n_dims));
    float theta = pos;
    for (int k = 0; k < i; ++k) {
        theta *= theta_scale;
    }
    const float ff    = freq_factors ? freq_factors[i] : 1.0f;
    const float angle = theta / ff;

    float s, c;
    sincosf(angle, &s, &c);

    float* head = x + (static_cast<size_t>(tok) * n_heads + h) * head_dim;
    const float x0 = head[i];
    const float x1 = head[i + half];
    head[i]        = x0 * c - x1 * s;
    head[i + half] = x0 * s + x1 * c;
}

// Interleaved (NORM) RoPE: rotates adjacent pairs (2*i, 2*i + 1) for i in [0, n_dims/2).
__global__ void rope_norm_f32_kernel(
    float* __restrict__         x,
    const float* __restrict__   freq_factors, // nullable
    int32_t                     m,
    int32_t                     n_heads,
    int32_t                     head_dim,
    int32_t                     n_dims,
    int32_t                     pos_start_arg,
    const int32_t* __restrict__ d_pos,        // nullable; overrides pos_start_arg when non-null
    const int32_t* __restrict__ d_depths,     // nullable; overrides tok offset when non-null
    float                       freq_base
) {
    const int half = n_dims >> 1;
    const int i    = threadIdx.x;
    const int h    = blockIdx.x;
    const int tok  = blockIdx.y;

    if (i >= half || h >= n_heads || tok >= m) {
        return;
    }

    const int pos_start     = d_pos ? *d_pos : pos_start_arg;
    const int tok_off       = d_depths ? d_depths[tok] : tok;
    const float pos         = static_cast<float>(pos_start + tok_off);
    const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(n_dims));
    float theta = pos;
    for (int k = 0; k < i; ++k) {
        theta *= theta_scale;
    }
    const float ff    = freq_factors ? freq_factors[i] : 1.0f;
    const float angle = theta / ff;

    float s, c;
    sincosf(angle, &s, &c);

    float* head = x + (static_cast<size_t>(tok) * n_heads + h) * head_dim;
    const float x0 = head[2 * i];
    const float x1 = head[2 * i + 1];
    head[2 * i]     = x0 * c - x1 * s;
    head[2 * i + 1] = x0 * s + x1 * c;
}

__device__ __forceinline__ float wave32_allreduce_sum_rope(float val) {
    val += __shfl_xor(val, 16);
    val += __shfl_xor(val, 8);
    val += __shfl_xor(val, 4);
    val += __shfl_xor(val, 2);
    val += __shfl_xor(val, 1);
    return val;
}

// Fused Q+K+V+gate split + QK-Norm + NeoX RoPE + KV-cache write (head_dim == 128).
// 1 wave32 per slot:
//   slot in [0, n_heads)                     -> Q head (RMSNorm + RoPE -> q_out)
//   slot in [n_heads, n_heads + n_kv_heads)  -> K head (RMSNorm + RoPE -> k_cache[pos])
//   slot in [n_heads + n_kv_heads, +n_kv)    -> V head (float4 copy -> v_cache[pos])
//   slot == n_heads + 2 * n_kv_heads         -> gate logits (copy -> gate_out)
__global__ __launch_bounds__(128) void qkvg_post_d128_kernel(
    const float* __restrict__ qkvg,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ freq_factors,
    float* __restrict__       q_out,
    float* __restrict__       k_cache,
    float* __restrict__       v_cache,
    float* __restrict__       gate_out,
    int32_t                   m,
    int32_t                   pos_start_arg,
    const int32_t* __restrict__ d_pos, // nullable; overrides pos_start_arg when non-null
    int32_t                   n_heads,
    int32_t                   n_kv_heads,
    int32_t                   n_dims,
    float                     freq_base,
    float                     eps
) {
    const int pos_start = d_pos ? *d_pos : pos_start_arg;
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int slot    = blockIdx.x * 4 + wave_id;
    const int tok     = blockIdx.y;

    const int total_slots = n_heads + 2 * n_kv_heads + 1;
    if (slot >= total_slots || tok >= m) {
        return;
    }

    const int q_dim  = n_heads * 128;
    const int kv_dim = n_kv_heads * 128;
    const int stride = q_dim + 2 * kv_dim + n_heads;
    const float* row = qkvg + static_cast<size_t>(tok) * stride;

    // Gate logits slot
    if (slot == n_heads + 2 * n_kv_heads) {
        if (lane < n_heads) {
            gate_out[static_cast<size_t>(tok) * n_heads + lane] = row[q_dim + 2 * kv_dim + lane];
        }
        return;
    }

    // V head slot: direct coalesced float4 copy to v_cache[pos_start + tok]
    if (slot >= n_heads + n_kv_heads) {
        const int kh = slot - (n_heads + n_kv_heads);
        const float4* src4 = reinterpret_cast<const float4*>(row + q_dim + kv_dim + kh * 128);
        float4* dst4 = reinterpret_cast<float4*>(
            v_cache + static_cast<size_t>(pos_start + tok) * kv_dim + kh * 128
        );
        dst4[lane] = src4[lane];
        return;
    }

    // Q or K head slot: RMSNorm + NeoX RoPE in registers (0 shared memory, 0 __syncthreads)
    const bool is_q = (slot < n_heads);
    const int  h    = is_q ? slot : (slot - n_heads);
    const float* src = is_q ? (row + h * 128) : (row + q_dim + h * 128);
    const float* nw  = is_q ? q_norm : k_norm;
    float* dst = is_q
        ? (q_out + static_cast<size_t>(tok) * q_dim + h * 128)
        : (k_cache + static_cast<size_t>(pos_start + tok) * kv_dim + h * 128);

    float v0 = src[lane];
    float v1 = src[lane + 32];
    float v2 = src[lane + 64];
    float v3 = src[lane + 96];

    float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    ss = wave32_allreduce_sum_rope(ss);
    const float inv_rms = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);

    v0 *= inv_rms * nw[lane];
    v1 *= inv_rms * nw[lane + 32];
    v2 *= inv_rms * nw[lane + 64];
    v3 *= inv_rms * nw[lane + 96];

    const float pos         = static_cast<float>(pos_start + tok);
    const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(n_dims));

    if (n_dims == 128) {
        // Pair 0: (lane, lane + 64)
        float theta0 = pos;
        for (int k = 0; k < lane; ++k) theta0 *= theta_scale;
        const float ff0 = freq_factors ? freq_factors[lane] : 1.0f;
        float s0, c0;
        sincosf(theta0 / ff0, &s0, &c0);
        const float r0 = v0 * c0 - v2 * s0;
        const float r2 = v0 * s0 + v2 * c0;

        // Pair 1: (lane + 32, lane + 96)
        float theta1 = theta0;
        for (int k = 0; k < 32; ++k) theta1 *= theta_scale;
        const float ff1 = freq_factors ? freq_factors[lane + 32] : 1.0f;
        float s1, c1;
        sincosf(theta1 / ff1, &s1, &c1);
        const float r1 = v1 * c1 - v3 * s1;
        const float r3 = v1 * s1 + v3 * c1;

        dst[lane]      = r0;
        dst[lane + 32] = r1;
        dst[lane + 64] = r2;
        dst[lane + 96] = r3;
    } else if (n_dims == 64) {
        // Partial RoPE: pair (lane, lane + 32), channels [64, 128) untouched
        float theta0 = pos;
        for (int k = 0; k < lane; ++k) theta0 *= theta_scale;
        const float ff0 = freq_factors ? freq_factors[lane] : 1.0f;
        float s0, c0;
        sincosf(theta0 / ff0, &s0, &c0);
        dst[lane]      = v0 * c0 - v1 * s0;
        dst[lane + 32] = v0 * s0 + v1 * c0;
        dst[lane + 64] = v2;
        dst[lane + 96] = v3;
    } else {
        dst[lane]      = v0;
        dst[lane + 32] = v1;
        dst[lane + 64] = v2;
        dst[lane + 96] = v3;
    }
}

// Fused Glimmer verify QK-Norm + optional SWA interleaved RoPE + KV cache write (head_dim == 128).
// Replaces 5 launches/layer (q_norm, k_norm, rope_q, rope_k, kv_write) with 1 launch.
// Exact same wave32 float4 RMSNorm and interleaved (2*i, 2*i+1) RoPE recurrence.
template <int FMT>
__global__ __launch_bounds__(128) void glimmer_verify_qk_norm_rope_kv_tree_d128_kernel(
    float* __restrict__         q,
    const float* __restrict__   k_in,
    const float* __restrict__   v_in,
    const float* __restrict__   q_norm,
    const float* __restrict__   k_norm,
    float* __restrict__         k_cache,
    float* __restrict__         v_cache,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_depths,
    int32_t                     m,
    int32_t                     n_heads,
    int32_t                     n_kv_heads,
    int32_t                     is_swa,
    float                       freq_base,
    float                       eps,
    KvLayout                    kv
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int slot    = blockIdx.x * 4 + wave_id;
    const int tok     = blockIdx.y;
    const int total_slots = n_heads + 2 * n_kv_heads;
    if (slot >= total_slots || tok >= m) return;

    const int pos_start = *d_pos;
    const int kv_dim    = n_kv_heads * 128;

    // V head slot: direct float4 copy into v_cache[pos_start + tok]
    if (slot >= n_heads + n_kv_heads) {
        const int kh = slot - (n_heads + n_kv_heads);
        const size_t src_off = (static_cast<size_t>(tok) * n_kv_heads + kh) * 128 + lane * 4;
        const size_t dst_off = static_cast<size_t>(swik_kv_slot(kv, pos_start + tok)) * kv_dim + static_cast<size_t>(kh) * 128 + lane * 4;
        swik_kv_store4<FMT>(v_cache, kv.v_scale, dst_off, *reinterpret_cast<const float4*>(v_in + src_off));
        return;
    }

    const bool is_q = (slot < n_heads);
    const int h     = is_q ? slot : (slot - n_heads);
    const size_t in_off = is_q
        ? ((static_cast<size_t>(tok) * n_heads + h) * 128 + lane * 4)
        : ((static_cast<size_t>(tok) * n_kv_heads + h) * 128 + lane * 4);
    const float4 xv = *reinterpret_cast<const float4*>((is_q ? q : k_in) + in_off);
    const float4 wv = *reinterpret_cast<const float4*>((is_q ? q_norm : k_norm) + lane * 4);

    float ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
    ss = wave32_allreduce_sum_rope(ss);
    const float inv_rms = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);
    float4 ov = {
        xv.x * inv_rms * wv.x,
        xv.y * inv_rms * wv.y,
        xv.z * inv_rms * wv.z,
        xv.w * inv_rms * wv.w
    };

    if (is_swa) {
        const int tok_off = d_depths ? d_depths[tok] : tok;
        const float pos   = static_cast<float>(pos_start + tok_off);
        const float theta_scale = powf(freq_base, -2.0f / 128.0f);
        float theta0 = pos;
        const int i0 = lane * 2;
        for (int k = 0; k < i0; ++k) {
            theta0 *= theta_scale;
        }
        const float theta1 = theta0 * theta_scale;
        float s0, c0, s1, c1;
        sincosf(theta0, &s0, &c0);
        sincosf(theta1, &s1, &c1);
        ov = float4{
            ov.x * c0 - ov.y * s0,
            ov.x * s0 + ov.y * c0,
            ov.z * c1 - ov.w * s1,
            ov.z * s1 + ov.w * c1
        };
    }

    if (is_q) {
        *reinterpret_cast<float4*>(q + in_off) = ov;
    } else {
        const size_t dst_off = static_cast<size_t>(swik_kv_slot(kv, pos_start + tok)) * kv_dim + static_cast<size_t>(h) * 128 + lane * 4;
        swik_kv_store4<FMT>(k_cache, kv.k_scale, dst_off, ov);
    }
}

// Fused DFlash QK-Norm + NeoX RoPE + KV-cache write (head_dim == 128).
// When q == nullptr, only processes K-Norm + NeoX RoPE + K/V cache write (for ingest_taps).
__global__ __launch_bounds__(128) void dflash_qk_norm_rope_kv_d128_kernel(
    float* __restrict__         q,       // nullable (if null, K+V only)
    const float* __restrict__   k_in,
    const float* __restrict__   v_in,
    const float* __restrict__   q_norm,  // nullable when q == nullptr
    const float* __restrict__   k_norm,
    float* __restrict__         k_cache,
    float* __restrict__         v_cache,
    const int32_t* __restrict__ d_pos,
    int32_t                     m,
    int32_t                     n_heads, // 0 when q == nullptr
    int32_t                     n_kv_heads,
    float                       freq_base,
    float                       eps
) {
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    const int slot    = blockIdx.x * 4 + wave_id;
    const int tok     = blockIdx.y;
    const int total_slots = n_heads + 2 * n_kv_heads;
    if (slot >= total_slots || tok >= m) return;

    const int pos_start = *d_pos;
    const int kv_dim    = n_kv_heads * 128;

    // V head slot
    if (slot >= n_heads + n_kv_heads) {
        const int kh = slot - (n_heads + n_kv_heads);
        const size_t src_off = (static_cast<size_t>(tok) * n_kv_heads + kh) * 128 + lane * 4;
        const size_t dst_off = static_cast<size_t>(pos_start + tok) * kv_dim + static_cast<size_t>(kh) * 128 + lane * 4;
        *reinterpret_cast<float4*>(v_cache + dst_off) = *reinterpret_cast<const float4*>(v_in + src_off);
        return;
    }

    // Q or K head slot: RMSNorm + NeoX RoPE (pairs (lane, lane+64) and (lane+32, lane+96))
    const bool is_q = (slot < n_heads);
    const int h     = is_q ? slot : (slot - n_heads);
    const float* src = is_q
        ? (q + (static_cast<size_t>(tok) * n_heads + h) * 128)
        : (k_in + (static_cast<size_t>(tok) * n_kv_heads + h) * 128);
    const float* nw = is_q ? q_norm : k_norm;
    float* dst = is_q
        ? (q + (static_cast<size_t>(tok) * n_heads + h) * 128)
        : (k_cache + static_cast<size_t>(pos_start + tok) * kv_dim + static_cast<size_t>(h) * 128);

    float v0 = src[lane];
    float v1 = src[lane + 32];
    float v2 = src[lane + 64];
    float v3 = src[lane + 96];

    float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    ss = wave32_allreduce_sum_rope(ss);
    const float inv_rms = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);

    v0 *= inv_rms * nw[lane];
    v1 *= inv_rms * nw[lane + 32];
    v2 *= inv_rms * nw[lane + 64];
    v3 *= inv_rms * nw[lane + 96];

    const float pos = static_cast<float>(pos_start + tok);
    const float theta0 = pos * powf(freq_base, -2.0f * static_cast<float>(lane) / 128.0f);
    const float theta1 = pos * powf(freq_base, -2.0f * static_cast<float>(lane + 32) / 128.0f);
    float s0, c0, s1, c1;
    sincosf(theta0, &s0, &c0);
    sincosf(theta1, &s1, &c1);

    dst[lane]      = v0 * c0 - v2 * s0;
    dst[lane + 64] = v0 * s0 + v2 * c0;
    dst[lane + 32] = v1 * c1 - v3 * s1;
    dst[lane + 96] = v1 * s1 + v3 * c1;
}

} // namespace

extern "C" {

int32_t my_hip_rope_neox_f32(
    float*       x,
    const float* freq_factors,
    int32_t      m,
    int32_t      n_heads,
    int32_t      head_dim,
    int32_t      n_dims,
    int32_t      pos_start,
    float        freq_base,
    void*        stream
) {
    if (m <= 0 || n_heads <= 0 || head_dim <= 0 || n_dims <= 0 || n_dims > head_dim || (n_dims & 1) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int half = n_dims >> 1;
    const dim3 block(half);
    const dim3 grid(n_heads, m);
    hipLaunchKernelGGL(
        rope_neox_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, freq_factors, m, n_heads, head_dim, n_dims, pos_start, nullptr, freq_base
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_rope_neox_dev_f32(
    float*         x,
    const float*   freq_factors,
    int32_t        m,
    int32_t        n_heads,
    int32_t        head_dim,
    int32_t        n_dims,
    const int32_t* d_pos,
    float          freq_base,
    void*          stream
) {
    if (!d_pos || m <= 0 || n_heads <= 0 || head_dim <= 0 || n_dims <= 0 || n_dims > head_dim || (n_dims & 1) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int half = n_dims >> 1;
    const dim3 block(half);
    const dim3 grid(n_heads, m);
    hipLaunchKernelGGL(
        rope_neox_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, freq_factors, m, n_heads, head_dim, n_dims, 0, d_pos, freq_base
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_rope_norm_f32(
    float*       x,
    const float* freq_factors,
    int32_t      m,
    int32_t      n_heads,
    int32_t      head_dim,
    int32_t      n_dims,
    int32_t      pos_start,
    float        freq_base,
    void*        stream
) {
    if (m <= 0 || n_heads <= 0 || head_dim <= 0 || n_dims <= 0 || n_dims > head_dim || (n_dims & 1) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int half = n_dims >> 1;
    const dim3 block(half);
    const dim3 grid(n_heads, m);
    hipLaunchKernelGGL(
        rope_norm_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, freq_factors, m, n_heads, head_dim, n_dims, pos_start, nullptr, nullptr, freq_base
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_rope_norm_dev_f32(
    float*         x,
    const float*   freq_factors,
    int32_t        m,
    int32_t        n_heads,
    int32_t        head_dim,
    int32_t        n_dims,
    const int32_t* d_pos,
    float          freq_base,
    void*          stream
) {
    if (!d_pos || m <= 0 || n_heads <= 0 || head_dim <= 0 || n_dims <= 0 || n_dims > head_dim || (n_dims & 1) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int half = n_dims >> 1;
    const dim3 block(half);
    const dim3 grid(n_heads, m);
    hipLaunchKernelGGL(
        rope_norm_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, freq_factors, m, n_heads, head_dim, n_dims, 0, d_pos, nullptr, freq_base
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_rope_norm_tree_dev_f32(
    float*         x,
    const float*   freq_factors,
    int32_t        m,
    int32_t        n_heads,
    int32_t        head_dim,
    int32_t        n_dims,
    const int32_t* d_pos,
    const int32_t* d_depths,
    float          freq_base,
    void*          stream
) {
    if (!d_pos || !d_depths || m <= 0 || n_heads <= 0 || head_dim <= 0 || n_dims <= 0 || n_dims > head_dim || (n_dims & 1) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int half = n_dims >> 1;
    const dim3 block(half);
    const dim3 grid(n_heads, m);
    hipLaunchKernelGGL(
        rope_norm_f32_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, freq_factors, m, n_heads, head_dim, n_dims, 0, d_pos, d_depths, freq_base
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_qkvg_post_f32(
    const float* qkvg,
    const float* q_norm,
    const float* k_norm,
    const float* freq_factors,
    float*       q_out,
    float*       k_cache,
    float*       v_cache,
    float*       gate_out,
    int32_t      m,
    int32_t      pos_start,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      n_dims,
    float        freq_base,
    float        eps,
    void*        stream
) {
    if (m <= 0 || head_dim != 128 || (n_dims != 128 && n_dims != 64)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int total_slots = n_heads + 2 * n_kv_heads + 1;
    const dim3 block(128); // 4 waves/block
    const dim3 grid((total_slots + 3) / 4, m);
    hipLaunchKernelGGL(
        qkvg_post_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        qkvg, q_norm, k_norm, freq_factors,
        q_out, k_cache, v_cache, gate_out,
        m, pos_start, nullptr, n_heads, n_kv_heads, n_dims, freq_base, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_qkvg_post_dev_f32(
    const float*   qkvg,
    const float*   q_norm,
    const float*   k_norm,
    const float*   freq_factors,
    float*         q_out,
    float*         k_cache,
    float*         v_cache,
    float*         gate_out,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        n_dims,
    float          freq_base,
    float          eps,
    void*          stream
) {
    if (!d_pos || head_dim != 128 || (n_dims != 128 && n_dims != 64)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int total_slots = n_heads + 2 * n_kv_heads + 1;
    const dim3 block(128);
    const dim3 grid((total_slots + 3) / 4, 1);
    hipLaunchKernelGGL(
        qkvg_post_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        qkvg, q_norm, k_norm, freq_factors,
        q_out, k_cache, v_cache, gate_out,
        1, 0, d_pos, n_heads, n_kv_heads, n_dims, freq_base, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_glimmer_verify_qk_norm_rope_kv_tree_dev_f32(
    float*         q,
    const float*   k_in,
    const float*   v_in,
    const float*   q_norm,
    const float*   k_norm,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    const int32_t* d_depths,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        is_swa,
    float          freq_base,
    float          eps,
    void*          stream
) {
    if (!d_pos || m <= 0 || head_dim != 128 || n_heads <= 0 || n_kv_heads <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int total_slots = n_heads + 2 * n_kv_heads;
    const dim3 block(128);
    const dim3 grid((total_slots + 3) / 4, m);
    SWIK_KV_LAUNCH(glimmer_verify_qk_norm_rope_kv_tree_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_in, v_in, q_norm, k_norm, k_cache, v_cache,
        d_pos, d_depths, m, n_heads, n_kv_heads, is_swa, freq_base, eps, swik_kv_layout
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_dflash_qk_norm_rope_kv_dev_f32(
    float*         q,
    const float*   k_in,
    const float*   v_in,
    const float*   q_norm,
    const float*   k_norm,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    float          freq_base,
    float          eps,
    void*          stream
) {
    if (!d_pos || m <= 0 || head_dim != 128 || n_kv_heads <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int eff_q = (q != nullptr) ? n_heads : 0;
    const int total_slots = eff_q + 2 * n_kv_heads;
    const dim3 block(128);
    const dim3 grid((total_slots + 3) / 4, m);
    hipLaunchKernelGGL(
        dflash_qk_norm_rope_kv_d128_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, k_in, v_in, q_norm, k_norm, k_cache, v_cache,
        d_pos, m, eff_q, n_kv_heads, freq_base, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
