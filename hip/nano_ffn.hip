// The small steps around the routed experts, fused.
//
//   nano_act_kernel      relu(16 tanh(x / 16))^2 + Q8_1 of the shared expert
//                        and Q8_K (with or without that activation) of the
//                        routed input, as two jobs of one launch
//   nano_combine_kernel  weighted sum of the chosen experts, RMSNorm, Q8_1
//
// Same bits as nano_relu_sqr_q8_1_kernel, nano_moe_quantize_q8k_warp_kernel,
// nano_moe_combine_{batch,split}_kernel, rms_norm_vec4_kernel and
// quantize_q8_1_f32_kernel.

#include "kernels.h"
#include "nano_wave.h"

#include <hip/hip_runtime.h>

namespace {

using namespace nano_wave;

__device__ __forceinline__ float relu_sqr(float x) {
    const float y = 16.0f * tanhf(x * 0.0625f);
    const float r = y > 0.0f ? y : 0.0f;
    return r * r;
}

__device__ __forceinline__ float4 relu_sqr4(const float4 v) {
    return make_float4(relu_sqr(v.x), relu_sqr(v.y), relu_sqr(v.z), relu_sqr(v.w));
}

// One Q8_K block (f32 scale, 256 signed bytes) by one wave.  A lane owns eight
// neighboring values, so it reads two 128-bit words and writes one 64-bit word
// instead of eight floats and eight single bytes.
template <bool kRelu>
__device__ __forceinline__ void store_q8k(const float* x, uint8_t* out) {
    const int lane = threadIdx.x & 31;
    const float4* p = reinterpret_cast<const float4*>(x) + 2 * lane;
    float4 a = p[0], b = p[1];
    if constexpr (kRelu) {
        a = relu_sqr4(a);
        b = relu_sqr4(b);
    }
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    // The first value of the largest magnitude gives the scale its sign.
    float amax = 0.0f, first = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float m = fabsf(v[i]);
        if (m > amax) {
            amax = m;
            first = v[i];
        }
    }
    float all = fmaxf(amax, swap16f(amax));
    all = fmaxf(all, swap_by8f(all));
    all = fmaxf(all, swap8f<4>(all));
    all = fmaxf(all, swap8f<2>(all));
    all = fmaxf(all, swap8f<1>(all));
    const uint32_t hit = static_cast<uint32_t>(__ballot(amax == all));
    const float max_v = sb32::lane_value(first, hit ? __builtin_ctz(hit) : 0);
    uint2 q;
    float d = 0.0f;
    if (all == 0.0f) {
        q.x = 0u;
        q.y = 0u;
    } else {
        const float iscale = -127.0f / max_v;
        d = 1.0f / iscale;
        int32_t c[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = q81_code(v[i], iscale);
        q.x = pack4(c[0], c[1], c[2], c[3]);
        q.y = pack4(c[4], c[5], c[6], c[7]);
    }
    uint32_t* o = reinterpret_cast<uint32_t*>(out);
    o[1 + 2 * lane] = q.x;
    o[2 + 2 * lane] = q.y;
    if (lane == 0) o[0] = __float_as_uint(d);
}

template <bool kReluQ8K>
__global__ void __launch_bounds__(256) nano_act_kernel(
    const float* __restrict__ x_shared,
    uint8_t* __restrict__     out_q81,
    int32_t                   shared_waves, // 128 values each
    const float* __restrict__ x_routed,
    uint8_t* __restrict__     out_q8k,
    int32_t                   q8k_blocks
) {
    const int tid = threadIdx.x;
    const int w = blockIdx.x * 8 + (tid >> 5);
    if (w < q8k_blocks) {
        store_q8k<kReluQ8K>(x_routed + static_cast<size_t>(w) * 256,
                            out_q8k + static_cast<size_t>(w) * 260);
    } else if (w < q8k_blocks + shared_waves) {
        const size_t i = w - q8k_blocks;
        const float4 v = reinterpret_cast<const float4*>(x_shared)[i * 32 + (tid & 31)];
        store_q81_vec4(reinterpret_cast<Q81*>(out_q81) + i * 4 + ((tid & 31) >> 3), relu_sqr4(v));
    }
}

// ---------------------------------------------------------------------------

constexpr int kThreads = 128;
constexpr int kD = 768;
constexpr int kD4 = kD / 4;       // 192: lanes 0..63 of the group take a second value
constexpr int kMaxUsed = 16;

struct CombineArgs {
    const float* down;      // [T][used][kD]; split: selected choices, packed
    const float* cpu_down;  // split: [used][kD] in host memory
    const float* weights;   // [T][used]
    const float* norm;      // [kD]
    uint8_t*     out_q8;    // [T][kD / 32] Q8_1 blocks
    uint64_t     gpu_mask;
    const int32_t* cpu_flag;
    int32_t*     status;
    int32_t      expected_flag;
    int32_t      max_spins;
    int32_t      used;
    float        eps;
};

template <int kUsed, bool kSplit>
__global__ void __launch_bounds__(kThreads) nano_combine_kernel(const CombineArgs a) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const bool two = tid + kThreads < kD4;
    __shared__ float s_sum[4];
    __shared__ int32_t s_ready;

    if constexpr (kSplit) {
        const uint64_t all = (1ull << a.used) - 1ull;
        if ((all & ~a.gpu_mask) != 0ull) {
            // One lane waits and decides for the group.  If every wave gave up
            // on its own, a late flag could leave some of them with old rows
            // and the status still 0.
            if (tid == 0) {
                int32_t spins = 0;
                bool ready;
                while (!(ready = __hip_atomic_load(a.cpu_flag, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM) == a.expected_flag) &&
                       ++spins <= a.max_spins) {
                }
                if (!ready && a.status != nullptr) {
                    __hip_atomic_store(a.status, -1, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                }
                s_ready = ready;
            }
            lds_barrier();
            if (!s_ready) return; // the host checks `status`
            // In every wave: they may sit in two CUs with a cache each.
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        }
    }

    float4 v0[kUsed], v1[kUsed];
    float w[kUsed];
    int packed = 0;
#pragma unroll
    for (int c = 0; c < kUsed; ++c) {
        if (c >= a.used) continue;
        const float* src;
        if constexpr (kSplit) {
            if ((a.gpu_mask >> c) & 1ull) src = a.down + static_cast<size_t>(packed++) * kD;
            else src = a.cpu_down + static_cast<size_t>(c) * kD;
        } else {
            src = a.down + (static_cast<size_t>(t) * a.used + c) * kD;
        }
        const float4* p = reinterpret_cast<const float4*>(src) + tid;
        v0[c] = p[0];
        if (two) v1[c] = p[kThreads];
        w[c] = a.weights[static_cast<size_t>(t) * a.used + c];
    }
    const float4* nw = reinterpret_cast<const float4*>(a.norm) + tid;
    const float4 n0 = nw[0];
    float4 n1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (two) n1 = nw[kThreads];

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), s1 = s0;
#pragma unroll
    for (int c = 0; c < kUsed; ++c) {
        if (c >= a.used) continue;
        s0 = make_float4(fmaf(v0[c].x, w[c], s0.x), fmaf(v0[c].y, w[c], s0.y),
                         fmaf(v0[c].z, w[c], s0.z), fmaf(v0[c].w, w[c], s0.w));
        if (two) {
            s1 = make_float4(fmaf(v1[c].x, w[c], s1.x), fmaf(v1[c].y, w[c], s1.y),
                             fmaf(v1[c].z, w[c], s1.z), fmaf(v1[c].w, w[c], s1.w));
        }
    }

    float partial = fmaf(s0.x, s0.x, 0.0f);
    partial = fmaf(s0.y, s0.y, partial);
    partial = fmaf(s0.z, s0.z, partial);
    partial = fmaf(s0.w, s0.w, partial);
    if (two) {
        partial = fmaf(s1.x, s1.x, partial);
        partial = fmaf(s1.y, s1.y, partial);
        partial = fmaf(s1.z, s1.z, partial);
        partial = fmaf(s1.w, s1.w, partial);
    }
    partial = sum_wave_16_to_1(partial);
    if ((tid & 31) == 0) s_sum[tid >> 5] = partial;
    lds_barrier();
    const float total = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
    const float inv = 1.0f / sqrtf(total / static_cast<float>(kD) + a.eps);

    Q81* q = reinterpret_cast<Q81*>(a.out_q8) + static_cast<size_t>(t) * (kD / 32) + (tid >> 3);
    store_q81_vec4(q, make_float4(s0.x * inv * n0.x, s0.y * inv * n0.y,
                                  s0.z * inv * n0.z, s0.w * inv * n0.w));
    if (two) { // whole waves: 128..191 are waves 0 and 1
        store_q81_vec4(q + kThreads / 8, make_float4(s1.x * inv * n1.x, s1.y * inv * n1.y,
                                                     s1.z * inv * n1.z, s1.w * inv * n1.w));
    }
}

} // namespace

extern "C" {

// Either job may be empty (`n_shared` or `q8k_blocks` 0).
int32_t my_hip_nano_act_f32(
    const float* x_shared,
    uint8_t*     out_q81,
    int32_t      n_shared,
    const float* x_routed,
    uint8_t*     out_q8k,
    int32_t      q8k_blocks,
    int32_t      relu_routed,
    void*        stream
) {
    if (n_shared < 0 || n_shared % 128 != 0 || q8k_blocks < 0 || n_shared + q8k_blocks == 0 ||
        (n_shared > 0 && (x_shared == nullptr || out_q81 == nullptr)) ||
        (q8k_blocks > 0 && (x_routed == nullptr || out_q8k == nullptr))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const int32_t waves = n_shared / 128;
    const dim3 grid((waves + q8k_blocks + 7) / 8), block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (relu_routed) {
        hipLaunchKernelGGL((nano_act_kernel<true>), grid, block, 0, s,
                           x_shared, out_q81, waves, x_routed, out_q8k, q8k_blocks);
    } else {
        hipLaunchKernelGGL((nano_act_kernel<false>), grid, block, 0, s,
                           x_shared, out_q81, waves, x_routed, out_q8k, q8k_blocks);
    }
    return static_cast<int32_t>(hipGetLastError());
}

// `cpu_down` null: every choice of every token is in `down`.  Otherwise one
// token whose choices outside `gpu_mask` come from host memory once `cpu_flag`
// holds `expected_flag`.
int32_t my_hip_nano_combine_norm_f32(
    const float*   down,
    const float*   cpu_down,
    const float*   weights,
    const float*   norm,
    uint8_t*       out_q8,
    int32_t        tokens,
    int32_t        used,
    int32_t        d,
    float          eps,
    uint64_t       gpu_mask,
    const int32_t* cpu_flag,
    int32_t        expected_flag,
    int32_t        max_spins,
    int32_t*       status,
    void*          stream
) {
    const bool split = cpu_down != nullptr;
    if ((down == nullptr && (!split || gpu_mask != 0ull)) || weights == nullptr || norm == nullptr || out_q8 == nullptr ||
        tokens <= 0 || used <= 0 || used > kMaxUsed || d != kD || (split && tokens != 1) ||
        (split && cpu_flag == nullptr && (((1ull << used) - 1ull) & ~gpu_mask) != 0ull)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const CombineArgs a = {down, cpu_down, weights, norm, out_q8, gpu_mask, cpu_flag, status,
                           expected_flag, max_spins, used, eps};
    const dim3 grid(tokens), block(kThreads);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (split) {
        if (used <= 10) hipLaunchKernelGGL((nano_combine_kernel<10, true>), grid, block, 0, s, a);
        else hipLaunchKernelGGL((nano_combine_kernel<kMaxUsed, true>), grid, block, 0, s, a);
    } else {
        if (used <= 10) hipLaunchKernelGGL((nano_combine_kernel<10, false>), grid, block, 0, s, a);
        else hipLaunchKernelGGL((nano_combine_kernel<kMaxUsed, false>), grid, block, 0, s, a);
    }
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
