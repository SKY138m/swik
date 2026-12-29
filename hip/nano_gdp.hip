// NemoChonk (Nano) GPU GDP kernels.
//
// A GDP layer has 24 heads, each with a 128x128 state.  q/k have 128
// channels, v has 64 channels padded with zeros to 128, and three Householder
// steps run per token.  The state layout is [head][row][col] = [head][j][i],
// matching the CPU reference (`state[head*d*d + j*d + i]`).
//
// The kernels are fixed to the validated NemoChonk dimensions:
//   d = 128, value width = 64, householders = 3, conv kernel = 4.

#include "kernels.h"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int32_t kD = 128;
constexpr int32_t kDV = 64;
constexpr int32_t kR = 3;
constexpr int32_t kKernel = 4;
constexpr int32_t kPerHead = kD + kR * (kD + kDV);
constexpr int32_t kSlots = (kPerHead + 127) / 128;
static_assert(kPerHead == 704, "unexpected GDP channels per head");
static_assert(kSlots == 6, "unexpected GDP channel slots per thread");

struct NanoGdpChan {
    int32_t kind;    // 0 = q, 1 = k, 2 = v
    int32_t stride;  // per-token stride in the q/k/v buffer
    int32_t off;     // per-token offset in the q/k/v buffer
    int32_t c;       // channel index in the concatenated qkv buffer
    int32_t valid;
};

__device__ __forceinline__ float nano_gdp_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Conv, silu, q/k L2 normalization, beta and g production for a chunk of
// tokens.  One block owns one head and keeps its 704-channel conv tail in
// registers across the whole chunk.  The double precision sums of squares
// follow the CPU reference: f32 square, f64 accumulation, f64 mean, f32 sqrt.
__global__ void __launch_bounds__(128) nano_gdp_prep_kernel(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ beta_lin,
    const float* __restrict__ alpha_lin,
    const float* __restrict__ conv_w,
    const float*              conv_in,
    const float* __restrict__ a,
    const float* __restrict__ dt_b,
    float* __restrict__       q_norm,
    float* __restrict__       k_norm,
    float* __restrict__       v_out,
    float* __restrict__       beta_out,
    float* __restrict__       g_out,
    float*                    conv_out,
    int32_t                   T,
    int32_t                   h,
    float                     l2_eps,
    float                     decay_min
) {
    const int32_t head = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t channels = h * kPerHead;

    __shared__ float  s_mixed[kPerHead];
    __shared__ double s_sq[4][kD];
    __shared__ float  s_scale[4];

    NanoGdpChan ch[kSlots];
    float hist[kSlots][kKernel - 1];
    float w[kSlots][kKernel];

#pragma unroll
    for (int32_t s = 0; s < kSlots; ++s) {
        const int32_t lc = tid + s * 128;
        NanoGdpChan c = {0, 0, 0, 0, 0};
        if (lc < kPerHead) {
            c.valid = 1;
            if (lc < kD) {
                c.kind = 0;
                c.stride = h * kD;
                c.off = head * kD + lc;
                c.c = head * kD + lc;
            } else if (lc < kD + kR * kD) {
                const int32_t kk = lc - kD;
                const int32_t step = kk / kD;
                const int32_t i = kk % kD;
                c.kind = 1;
                c.stride = kR * h * kD;
                c.off = step * h * kD + head * kD + i;
                c.c = h * kD + c.off;
            } else {
                const int32_t vv = lc - kD - kR * kD;
                const int32_t step = vv / kDV;
                const int32_t j = vv % kDV;
                c.kind = 2;
                c.stride = kR * h * kDV;
                c.off = step * h * kDV + head * kDV + j;
                c.c = h * kD + kR * h * kD + c.off;
            }
            for (int32_t tap = 0; tap < kKernel - 1; ++tap) {
                hist[s][tap] = conv_in[tap * channels + c.c];
            }
            for (int32_t tap = 0; tap < kKernel; ++tap) {
                w[s][tap] = conv_w[c.c * kKernel + tap];
            }
        }
        ch[s] = c;
    }

    for (int32_t t = 0; t < T; ++t) {
#pragma unroll
        for (int32_t s = 0; s < kSlots; ++s) {
            if (!ch[s].valid) {
                continue;
            }
            const int32_t lc = tid + s * 128;
            const float* src = ch[s].kind == 0 ? q_raw
                             : ch[s].kind == 1 ? k_raw
                                               : v_raw;
            const int32_t at = t * ch[s].stride + ch[s].off;
            const float raw = src[at];
            float acc = 0.0f;
            for (int32_t tap = 0; tap < kKernel - 1; ++tap) {
                acc = __fadd_rn(acc, __fmul_rn(hist[s][tap], w[s][tap]));
            }
            acc = __fadd_rn(acc, __fmul_rn(raw, w[s][kKernel - 1]));
            const float mixed = nano_gdp_silu(acc);
            s_mixed[lc] = mixed;
            if (ch[s].kind == 2) {
                v_out[at] = mixed;
            }
            hist[s][0] = hist[s][1];
            hist[s][1] = hist[s][2];
            hist[s][2] = raw;
        }
        __syncthreads();

        const float qv = s_mixed[tid];
        const float kv0 = s_mixed[kD + 0 * kD + tid];
        const float kv1 = s_mixed[kD + 1 * kD + tid];
        const float kv2 = s_mixed[kD + 2 * kD + tid];
        s_sq[0][tid] = static_cast<double>(__fmul_rn(qv, qv));
        s_sq[1][tid] = static_cast<double>(__fmul_rn(kv0, kv0));
        s_sq[2][tid] = static_cast<double>(__fmul_rn(kv1, kv1));
        s_sq[3][tid] = static_cast<double>(__fmul_rn(kv2, kv2));
        __syncthreads();

        if (tid < 4) {
            double sum = 0.0;
            for (int32_t i = 0; i < kD; ++i) {
                sum += s_sq[tid][i];
            }
            const float mean = static_cast<float>(sum / static_cast<double>(kD));
            s_scale[tid] = 1.0f / sqrtf(mean + l2_eps / static_cast<float>(kD));
        }
        __syncthreads();

        const float s2 = 1.0f / sqrtf(static_cast<float>(kD));
        q_norm[t * h * kD + head * kD + tid] =
            __fmul_rn(__fmul_rn(qv, s_scale[0]), s2);
        k_norm[t * kR * h * kD + 0 * h * kD + head * kD + tid] =
            __fmul_rn(__fmul_rn(kv0, s_scale[1]), s2);
        k_norm[t * kR * h * kD + 1 * h * kD + head * kD + tid] =
            __fmul_rn(__fmul_rn(kv1, s_scale[2]), s2);
        k_norm[t * kR * h * kD + 2 * h * kD + head * kD + tid] =
            __fmul_rn(__fmul_rn(kv2, s_scale[3]), s2);

        if (tid < kR) {
            const int32_t step = tid;
            const int32_t idx = t * kR * h + head + h * step;
            beta_out[idx] = 1.0f / (1.0f + expf(-beta_lin[idx]));
        }
        if (tid == kR) {
            const float x = __fadd_rn(alpha_lin[t * h + head], dt_b[head]);
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            float gv = __fmul_rn(a[head], sp);
            if (decay_min < 0.0f) {
                gv = fminf(fmaxf(gv, decay_min), 0.0f);
            }
            g_out[t * h + head] = gv;
        }
        __syncthreads();
    }

#pragma unroll
    for (int32_t s = 0; s < kSlots; ++s) {
        if (!ch[s].valid) {
            continue;
        }
        for (int32_t tap = 0; tap < kKernel - 1; ++tap) {
            conv_out[tap * channels + ch[s].c] = hist[s][tap];
        }
    }
}

// Prompt-path preparation: conv, SiLU, q/k L2 normalization, beta and gate.
// Unlike the serial chunk kernel above, one block owns (token, head), so the
// conv window and the four 128-wide norms are independent across tokens.  The
// arithmetic order and the double-precision squares match the serial kernel;
// the conv tail is written by a separate kernel after this one, so the initial
// tail can be read without racing its update.
__global__ void __launch_bounds__(128) nano_gdp_prep_parallel_kernel(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ beta_lin,
    const float* __restrict__ alpha_lin,
    const float* __restrict__ conv_w,
    const float*              conv_in,
    const float* __restrict__ a,
    const float* __restrict__ dt_b,
    float* __restrict__       q_norm,
    float* __restrict__       k_norm,
    float* __restrict__       v_out,
    float* __restrict__       beta_out,
    float* __restrict__       g_out,
    int32_t                   T,
    int32_t                   h,
    float                     l2_eps,
    float                     decay_min
) {
    const int32_t head = blockIdx.y;
    const int32_t t = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t channels = h * kPerHead;

    __shared__ float s_mixed[kPerHead];
    __shared__ double s_sq[4][kD];
    __shared__ float s_scale[4];

    NanoGdpChan ch[kSlots];
    float w[kSlots][kKernel];
#pragma unroll
    for (int32_t s = 0; s < kSlots; ++s) {
        const int32_t lc = tid + s * 128;
        NanoGdpChan c = {0, 0, 0, 0, 0};
        if (lc < kPerHead) {
            c.valid = 1;
            if (lc < kD) {
                c.kind = 0;
                c.stride = h * kD;
                c.off = head * kD + lc;
                c.c = head * kD + lc;
            } else if (lc < kD + kR * kD) {
                const int32_t kk = lc - kD;
                const int32_t step = kk / kD;
                const int32_t i = kk % kD;
                c.kind = 1;
                c.stride = kR * h * kD;
                c.off = step * h * kD + head * kD + i;
                c.c = h * kD + c.off;
            } else {
                const int32_t vv = lc - kD - kR * kD;
                const int32_t step = vv / kDV;
                const int32_t j = vv % kDV;
                c.kind = 2;
                c.stride = kR * h * kDV;
                c.off = step * h * kDV + head * kDV + j;
                c.c = h * kD + kR * h * kD + c.off;
            }
            for (int32_t tap = 0; tap < kKernel; ++tap) {
                w[s][tap] = conv_w[c.c * kKernel + tap];
            }
        }
        ch[s] = c;
    }

#pragma unroll
    for (int32_t s = 0; s < kSlots; ++s) {
        if (!ch[s].valid) {
            continue;
        }
        const int32_t lc = tid + s * 128;
        const float* src = ch[s].kind == 0 ? q_raw
                         : ch[s].kind == 1 ? k_raw
                                           : v_raw;
        const int32_t stride = ch[s].stride;
        const int32_t off = ch[s].off;
        const int32_t at = t * stride + off;
        const float h0 = (t >= 3) ? src[(t - 3) * stride + off]
                                  : conv_in[t * channels + ch[s].c];
        const float h1 = (t >= 2) ? src[(t - 2) * stride + off]
                                  : conv_in[(t + 1) * channels + ch[s].c];
        const float h2 = (t >= 1) ? src[(t - 1) * stride + off]
                                  : conv_in[2 * channels + ch[s].c];
        const float raw = src[at];
        float acc = 0.0f;
        acc = __fadd_rn(acc, __fmul_rn(h0, w[s][0]));
        acc = __fadd_rn(acc, __fmul_rn(h1, w[s][1]));
        acc = __fadd_rn(acc, __fmul_rn(h2, w[s][2]));
        acc = __fadd_rn(acc, __fmul_rn(raw, w[s][3]));
        const float mixed = nano_gdp_silu(acc);
        s_mixed[lc] = mixed;
        if (ch[s].kind == 2) {
            v_out[at] = mixed;
        }
    }
    __syncthreads();

    const float qv = s_mixed[tid];
    const float kv0 = s_mixed[kD + tid];
    const float kv1 = s_mixed[kD + kD + tid];
    const float kv2 = s_mixed[kD + 2 * kD + tid];
    s_sq[0][tid] = static_cast<double>(__fmul_rn(qv, qv));
    s_sq[1][tid] = static_cast<double>(__fmul_rn(kv0, kv0));
    s_sq[2][tid] = static_cast<double>(__fmul_rn(kv1, kv1));
    s_sq[3][tid] = static_cast<double>(__fmul_rn(kv2, kv2));
    __syncthreads();
    if (tid < 4) {
        double sum = 0.0;
        for (int32_t i = 0; i < kD; ++i) {
            sum += s_sq[tid][i];
        }
        const float mean = static_cast<float>(sum / static_cast<double>(kD));
        s_scale[tid] = 1.0f / sqrtf(mean + l2_eps / static_cast<float>(kD));
    }
    __syncthreads();
    const float s2 = 1.0f / sqrtf(static_cast<float>(kD));
    q_norm[t * h * kD + head * kD + tid] =
        __fmul_rn(__fmul_rn(qv, s_scale[0]), s2);
    k_norm[t * kR * h * kD + 0 * h * kD + head * kD + tid] =
        __fmul_rn(__fmul_rn(kv0, s_scale[1]), s2);
    k_norm[t * kR * h * kD + 1 * h * kD + head * kD + tid] =
        __fmul_rn(__fmul_rn(kv1, s_scale[2]), s2);
    k_norm[t * kR * h * kD + 2 * h * kD + head * kD + tid] =
        __fmul_rn(__fmul_rn(kv2, s_scale[3]), s2);
    if (tid < kR) {
        const int32_t idx = t * kR * h + head + h * tid;
        beta_out[idx] = 1.0f / (1.0f + expf(-beta_lin[idx]));
    }
    if (tid == kR) {
        const float x = __fadd_rn(alpha_lin[t * h + head], dt_b[head]);
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        float gv = __fmul_rn(a[head], sp);
        if (decay_min < 0.0f) {
            gv = fminf(fmaxf(gv, decay_min), 0.0f);
        }
        g_out[t * h + head] = gv;
    }
}

// Write the three raw inputs that remain as the conv tail after a prompt
// chunk.  For T >= 4 this is independent of the incoming tail.
__global__ void __launch_bounds__(256) nano_gdp_conv_tail_kernel(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    float* __restrict__ conv_out,
    int32_t T,
    int32_t h
) {
    const int32_t channels = h * kPerHead;
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const float* src;
    int32_t stride;
    int32_t off;
    if (c < h * kD) {
        src = q_raw;
        stride = h * kD;
        off = c;
    } else if (c < h * kD + kR * h * kD) {
        src = k_raw;
        stride = kR * h * kD;
        off = c - h * kD;
    } else {
        src = v_raw;
        stride = kR * h * kDV;
        off = c - h * kD - kR * h * kD;
    }
    for (int32_t tap = 0; tap < kKernel - 1; ++tap) {
        const int32_t token = T - (kKernel - 1) + tap;
        conv_out[tap * channels + c] = src[token * stride + off];
    }
}

// Apply GDP to T tokens.  Only the 64 state rows that the q read-out uses are
// stored and updated; rows 64..127 of the CPU/ggml square state are never read
// and are pure padding.  Four threads cooperate on one 128-element row; each
// thread keeps 32 of its elements in registers for the complete token loop.  A
// block owns 32 rows of one head (two grid blocks cover the 64 rows), so the
// whole observable state stays in registers without spills.  The state is
// loaded once from state_in and stored once to state_out, so decode is the
// T=1 case and a long chunk amortizes the state traffic.
constexpr int32_t kSub = 4;
constexpr int32_t kElems = kD / kSub;

__global__ void __launch_bounds__(128) nano_gdp_apply_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    const float*              state_in,
    float*                    state_out,
    float* __restrict__       out,
    int32_t                   T,
    int32_t                   h,
    float                     scale
) {
    const int32_t head = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t sub = tid & 3;
    const int32_t j = blockIdx.x * 32 + (tid >> 2); // 0..63

    __shared__ float s_q[kD];
    __shared__ float s_k[kR][kD];

    float row[kElems];
    const size_t row_base = (static_cast<size_t>(head) * kDV + j) * kD;
#pragma unroll
    for (int32_t e = 0; e < kElems; ++e) {
        row[e] = state_in[row_base + e * kSub + sub];
    }

    for (int32_t t = 0; t < T; ++t) {
        s_q[tid] = q_norm[t * h * kD + head * kD + tid];
#pragma unroll
        for (int32_t step = 0; step < kR; ++step) {
            s_k[step][tid] =
                k_norm[t * kR * h * kD + step * h * kD + head * kD + tid];
        }
        __syncthreads();

        const float decay = expf(g[t * h + head]);
#pragma unroll
        for (int32_t step = 0; step < kR; ++step) {
            if (step == 0) {
#pragma unroll
                for (int32_t e = 0; e < kElems; ++e) {
                    row[e] = __fmul_rn(row[e], decay);
                }
            }

            float dot = 0.0f;
#pragma unroll
            for (int32_t e = 0; e < kElems; ++e) {
                dot = __fadd_rn(
                    dot,
                    __fmul_rn(row[e], s_k[step][e * kSub + sub])
                );
            }
            dot = __fadd_rn(dot, __shfl_xor(dot, 1));
            dot = __fadd_rn(dot, __shfl_xor(dot, 2));

            const float b = beta[t * kR * h + head + h * step];
            const float value =
                v[t * kR * h * kDV + step * h * kDV + head * kDV + j];
            const float delta = __fmul_rn(__fsub_rn(value, dot), b);
#pragma unroll
            for (int32_t e = 0; e < kElems; ++e) {
                row[e] = __fadd_rn(
                    row[e],
                    __fmul_rn(s_k[step][e * kSub + sub], delta)
                );
            }

            if (step == kR - 1) {
                float qdot = 0.0f;
#pragma unroll
                for (int32_t e = 0; e < kElems; ++e) {
                    qdot = __fadd_rn(
                        qdot,
                        __fmul_rn(row[e], s_q[e * kSub + sub])
                    );
                }
                qdot = __fadd_rn(qdot, __shfl_xor(qdot, 1));
                qdot = __fadd_rn(qdot, __shfl_xor(qdot, 2));
                if (sub == 0) {
                    out[t * h * kDV + head * kDV + j] =
                        __fmul_rn(qdot, scale);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int32_t e = 0; e < kElems; ++e) {
        state_out[row_base + e * kSub + sub] = row[e];
    }
}

// Row-parallel version for prompt chunks.  The 64 observable rows of each head
// are independent, so eight 1-warp blocks per head can update them instead of
// two 128-thread blocks.  Each row still uses four threads and the exact same
// per-thread accumulation/shuffle order as the decode kernel, keeping GDP
// arithmetic bit-identical between decode and prompt chunks.
__global__ void __launch_bounds__(64) nano_gdp_apply_batch_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    const float*              state_in,
    float*                    state_out,
    float* __restrict__       out,
    int32_t                   T,
    int32_t                   h,
    float                     scale
) {
    const int32_t head = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t sub = tid & 3;
    const int32_t j = blockIdx.x * 16 + (tid >> 2); // 0..63

    __shared__ float s_q[kD];
    __shared__ float s_k[kR][kD];

    float row[kElems];
    const size_t row_base = (static_cast<size_t>(head) * kDV + j) * kD;
#pragma unroll
    for (int32_t e = 0; e < kElems; ++e) {
        row[e] = state_in[row_base + e * kSub + sub];
    }

    for (int32_t t = 0; t < T; ++t) {
        for (int32_t i = tid; i < kD; i += blockDim.x) {
            s_q[i] = q_norm[t * h * kD + head * kD + i];
        }
        for (int32_t i = tid; i < kR * kD; i += blockDim.x) {
            const int32_t step = i / kD;
            const int32_t e = i - step * kD;
            s_k[step][e] =
                k_norm[t * kR * h * kD + step * h * kD + head * kD + e];
        }
        __syncthreads();

        const float decay = expf(g[t * h + head]);
#pragma unroll
        for (int32_t step = 0; step < kR; ++step) {
            if (step == 0) {
#pragma unroll
                for (int32_t e = 0; e < kElems; ++e) {
                    row[e] = __fmul_rn(row[e], decay);
                }
            }

            float dot = 0.0f;
#pragma unroll
            for (int32_t e = 0; e < kElems; ++e) {
                dot = __fadd_rn(
                    dot,
                    __fmul_rn(row[e], s_k[step][e * kSub + sub])
                );
            }
            dot = __fadd_rn(dot, __shfl_xor(dot, 1));
            dot = __fadd_rn(dot, __shfl_xor(dot, 2));

            const float b = beta[t * kR * h + head + h * step];
            const float value =
                v[t * kR * h * kDV + step * h * kDV + head * kDV + j];
            const float delta = __fmul_rn(__fsub_rn(value, dot), b);
#pragma unroll
            for (int32_t e = 0; e < kElems; ++e) {
                row[e] = __fadd_rn(
                    row[e],
                    __fmul_rn(s_k[step][e * kSub + sub], delta)
                );
            }

            if (step == kR - 1) {
                float qdot = 0.0f;
#pragma unroll
                for (int32_t e = 0; e < kElems; ++e) {
                    qdot = __fadd_rn(
                        qdot,
                        __fmul_rn(row[e], s_q[e * kSub + sub])
                    );
                }
                qdot = __fadd_rn(qdot, __shfl_xor(qdot, 1));
                qdot = __fadd_rn(qdot, __shfl_xor(qdot, 2));
                if (sub == 0) {
                    out[t * h * kDV + head * kDV + j] =
                        __fmul_rn(qdot, scale);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int32_t e = 0; e < kElems; ++e) {
        state_out[row_base + e * kSub + sub] = row[e];
    }
}

// Output gate, per-head RMSNorm over the 64-wide value vector, and ssm_norm.
// One warp handles one (token, head) pair.  The sum of squares is accumulated
// in f64 in j=0..63 order, matching the CPU reference.
__global__ void __launch_bounds__(32) nano_gdp_post_kernel(
    const float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ ssm_norm,
    float* __restrict__       gated,
    int32_t                   T,
    int32_t                   h,
    float                     eps
) {
    const int32_t head = blockIdx.x;
    const int32_t t = blockIdx.y;
    const int32_t lane = threadIdx.x;
    __shared__ float  s_val[kDV];
    __shared__ double s_sq[kDV];

    for (int32_t j = lane; j < kDV; j += 32) {
        const int32_t idx = t * h * kDV + head * kDV + j;
        const float v = __fmul_rn(out[idx], nano_gdp_silu(gate[idx]));
        s_val[j] = v;
        s_sq[j] = static_cast<double>(__fmul_rn(v, v));
    }
    __syncthreads();

    double sum = 0.0;
    for (int32_t j = 0; j < kDV; ++j) {
        sum += s_sq[j];
    }
    const float mean = static_cast<float>(sum / static_cast<double>(kDV));
    const float inv = 1.0f / sqrtf(mean + eps);

    for (int32_t j = lane; j < kDV; j += 32) {
        const int32_t idx = t * h * kDV + head * kDV + j;
        gated[idx] = __fmul_rn(
            __fmul_rn(s_val[j], inv),
            ssm_norm[head * kDV + j]
        );
    }
}

} // namespace

extern "C" {

int32_t my_hip_nano_gdp_prep_f32(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* beta_lin,
    const float* alpha_lin,
    const float* conv_w,
    const float* conv_in,
    const float* a,
    const float* dt_b,
    float*       q_norm,
    float*       k_norm,
    float*       v_out,
    float*       beta_out,
    float*       g_out,
    float*       conv_out,
    int32_t      T,
    int32_t      h,
    float        l2_eps,
    float        decay_min,
    int32_t      parallel,
    void*        stream
) {
    if (T <= 0 || h <= 0 || h > 256) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (parallel && T >= 32) {
        const int32_t channels = h * kPerHead;
        const dim3 block(128);
        const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(h));
        hipLaunchKernelGGL(
            nano_gdp_prep_parallel_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            q_raw, k_raw, v_raw, beta_lin, alpha_lin, conv_w, conv_in, a, dt_b,
            q_norm, k_norm, v_out, beta_out, g_out,
            T, h, l2_eps, decay_min
        );
        if (hipGetLastError() != hipSuccess) {
            return static_cast<int32_t>(hipGetLastError());
        }
        const dim3 tail_block(256);
        const dim3 tail_grid(static_cast<unsigned int>((channels + 255) / 256));
        hipLaunchKernelGGL(
            nano_gdp_conv_tail_kernel,
            tail_grid, tail_block, 0, static_cast<hipStream_t>(stream),
            q_raw, k_raw, v_raw, conv_out, T, h
        );
        return static_cast<int32_t>(hipGetLastError());
    }
    const dim3 block(128);
    const dim3 grid(h);
    hipLaunchKernelGGL(
        nano_gdp_prep_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q_raw, k_raw, v_raw, beta_lin, alpha_lin, conv_w, conv_in, a, dt_b,
        q_norm, k_norm, v_out, beta_out, g_out, conv_out,
        T, h, l2_eps, decay_min
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_gdp_apply_f32(
    const float* q_norm,
    const float* k_norm,
    const float* v,
    const float* beta,
    const float* g,
    const float* state_in,
    float*       state_out,
    float*       out,
    int32_t      T,
    int32_t      h,
    float        scale,
    void*        stream
) {
    if (T <= 0 || h <= 0 || h > 256) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (T > 8) {
        const dim3 block(64);
        const dim3 grid(4, h);
        hipLaunchKernelGGL(
            nano_gdp_apply_batch_kernel,
            grid, block, 0, static_cast<hipStream_t>(stream),
            q_norm, k_norm, v, beta, g, state_in, state_out, out, T, h, scale
        );
        return static_cast<int32_t>(hipGetLastError());
    }
    const dim3 block(128);
    const dim3 grid(2, h);
    hipLaunchKernelGGL(
        nano_gdp_apply_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q_norm, k_norm, v, beta, g, state_in, state_out, out, T, h, scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_gdp_post_f32(
    const float* out,
    const float* gate,
    const float* ssm_norm,
    float*       gated,
    int32_t      T,
    int32_t      h,
    float        eps,
    void*        stream
) {
    if (T <= 0 || h <= 0 || h > 256) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(32);
    const dim3 grid(h, T);
    hipLaunchKernelGGL(
        nano_gdp_post_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        out, gate, ssm_norm, gated, T, h, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
