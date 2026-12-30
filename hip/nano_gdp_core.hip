// GDP between the input projections and the output projection, in one launch.
//
// Replaces nano_gdp_prep_kernel, nano_gdp_apply_kernel, nano_gdp_post_kernel
// and the Q8_1 quantizer for decode and verify.  One workgroup of eight waves
// owns a head: the conv tail and all 64 state rows stay in registers over the
// token loop, normalized q/k, v and the 64 outputs pass through LDS, and the
// result leaves as Q8_1 blocks for the output projection.
//
// Arithmetic and order are those of the kernels it replaces, except the f64
// sums of squares, which are added as a tree instead of one 128-step chain on
// one thread.  Every caller that has to match bit for bit (decode, verify,
// prefix commit) uses this kernel.

#include "kernels.h"
#include "nano_wave.h"

#include <hip/hip_runtime.h>

namespace {

using namespace nano_wave;

constexpr int kD = 128;
constexpr int kDV = 64;
constexpr int kR = 3;
constexpr int kTail = 3;                       // conv length 4
constexpr int kPerHead = kD + kR * (kD + kDV); // 704 conv channels
constexpr int kSub = 4;                        // lanes per state row
constexpr int kElems = kD / kSub;

struct CoreArgs {
    const float* q_raw;     // [T][h][128]
    const float* k_raw;     // [T][3][h][128]
    const float* v_raw;     // [T][3][h][64]
    const float* gate;      // [T][h][64]
    const float* beta_lin;  // [T][3][h]
    const float* alpha_lin; // [T][h]
    const float* conv_w;    // [channels][4]
    const float* conv_in;   // [3][channels]; may equal conv_out
    float*       conv_out;
    const float* a;         // [h]
    const float* dt_b;      // [h]
    const float* ssm_norm;  // [h][64]
    const float* state_in;  // [h][64][128]; may equal state_out
    float*       state_out;
    uint8_t*     out_q8;    // [T][h * 2] Q8_1 blocks; null: state update only
    int32_t      T;
    int32_t      h;
    float        l2_eps;
    float        decay_min;
    float        scale;
    float        rms_eps;
};

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// Exchange across a 4-lane group: lane r holds M[r][0..3] before and M[0..3][r]
// after.  Its own inverse.
template <int K, int P, int Q>
__device__ __forceinline__ void swap_pair(float* v) {
    const bool hi = (threadIdx.x & K) != 0;
    const float got = swap8f<K>(hi ? v[P] : v[Q]);
    if (hi) v[P] = got; else v[Q] = got;
}

__device__ __forceinline__ void transpose4(float* v) {
    swap_pair<1, 0, 1>(v);
    swap_pair<1, 2, 3>(v);
    swap_pair<2, 0, 2>(v);
    swap_pair<2, 1, 3>(v);
}

// One conv channel: three tail inputs, four taps, up to MT new inputs.
template <int MT>
struct Channel {
    float  hist[kTail];
    float4 w;
    float  raw[MT];

    // The next input is always raw[0]: a shift costs one move per slot, while an
    // index that varies would push the array out of registers.
    __device__ __forceinline__ float step() {
        const float x = raw[0];
#pragma unroll
        for (int c = 0; c + 1 < MT; ++c) raw[c] = raw[c + 1];
        float acc = hist[0] * w.x;
        acc = fmaf(hist[1], w.y, acc);
        acc = fmaf(hist[2], w.z, acc);
        acc = fmaf(x, w.w, acc);
        hist[0] = hist[1];
        hist[1] = hist[2];
        hist[2] = x;
        return silu(acc);
    }
};

// kLoop: more than MT tokens.  Without the loop the token reads join the reads
// before it; with it the compiler makes them wait for those.
template <int MT, bool kLoop>
__global__ void __launch_bounds__(256) nano_gdp_core_kernel(const CoreArgs a) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int h = a.h;
    const int channels = h * kPerHead;

    // q and k0..k2: waves 2n and 2n + 1 own the halves of vector n.
    const int vec = wave >> 1;
    const int e0 = (wave & 1) * 64 + lane;
    // v0..v2: waves 0..5 own 32 values each; waves 6 and 7 none.
    const bool has_v = wave < 2 * kR;
    const int vstep = has_v ? vec : 0;
    const int v0 = (wave & 1) * 32 + lane;
    // State rows: four lanes per row, 64 rows.
    const int j = tid >> 2, sub = tid & 3;

    __shared__ float  s_qk[1 + kR][kD];
    __shared__ float  s_v[kR][kDV];
    __shared__ float  s_out[kDV];
    __shared__ double s_part[1 + kR][2];

    const float* qk_src = vec == 0 ? a.q_raw : a.k_raw;
    const int qk_stride = vec == 0 ? h * kD : kR * h * kD;
    const int qk_off = (vec == 0 ? 0 : (vec - 1) * h * kD) + head * kD + e0;
    const int qk_ch = vec * h * kD + head * kD + e0;
    const int v_stride = kR * h * kDV;
    const int v_off = vstep * h * kDV + head * kDV + v0;
    const int v_ch = (1 + kR) * h * kD + v_off;

    // Every VRAM read below is issued before the first one is needed.
    float row[kElems];
    const size_t row_base = (static_cast<size_t>(head) * kDV + j) * kD;
    {
        const float4* s = reinterpret_cast<const float4*>(a.state_in + row_base) + sub;
#pragma unroll
        for (int c = 0; c < kElems / 4; ++c) {
            const float4 v = s[c * 4];
            row[c * 4 + 0] = v.x;
            row[c * 4 + 1] = v.y;
            row[c * 4 + 2] = v.z;
            row[c * 4 + 3] = v.w;
        }
    }
    Channel<MT> qk[2], cv;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = qk_ch + 32 * i;
#pragma unroll
        for (int tap = 0; tap < kTail; ++tap) qk[i].hist[tap] = a.conv_in[tap * channels + c];
        qk[i].w = reinterpret_cast<const float4*>(a.conv_w)[c];
    }
    // Waves 6 and 7 repeat the reads of waves 0 and 1: a branch around them would
    // make the others wait between the reads of two tokens.
#pragma unroll
    for (int tap = 0; tap < kTail; ++tap) cv.hist[tap] = a.conv_in[tap * channels + v_ch];
    cv.w = reinterpret_cast<const float4*>(a.conv_w)[v_ch];

    const bool writes_out = wave == 0 && a.out_q8 != nullptr;
    float sn0 = 0.0f, sn1 = 0.0f;
    if (writes_out) {
        sn0 = a.ssm_norm[head * kDV + lane];
        sn1 = a.ssm_norm[head * kDV + 32 + lane];
    }
    const float slope = a.a[head], dt = a.dt_b[head];

    const int T = MT == 1 ? 1 : a.T;
    for (int first = 0; first == 0 || (kLoop && first < T); first += MT) {
        const int count = T - first < MT ? T - first : MT;
        float g0[MT], g1[MT], beta_in[MT][kR], alpha_in[MT];
#pragma unroll
        for (int c = 0; c < MT; ++c) {
            // Slots past `count` read the last token again and are not used.
            const int t = first + (c < count ? c : count - 1);
#pragma unroll
            for (int i = 0; i < 2; ++i) qk[i].raw[c] = qk_src[t * qk_stride + qk_off + 32 * i];
            cv.raw[c] = a.v_raw[t * v_stride + v_off];
            alpha_in[c] = a.alpha_lin[t * h + head];
#pragma unroll
            for (int s = 0; s < kR; ++s) beta_in[c][s] = a.beta_lin[(t * kR + s) * h + head];
        }
        if (writes_out) {
#pragma unroll
            for (int c = 0; c < MT; ++c) {
                const int t = first + (c < count ? c : count - 1);
                g0[c] = a.gate[(t * h + head) * kDV + lane];
                g1[c] = a.gate[(t * h + head) * kDV + 32 + lane];
            }
        }
        if (first == 0) {
#pragma unroll
            for (int c = 0; c < kElems / 4; ++c) transpose4(row + 4 * c);
        }

        for (int c = 0; c < count; ++c) {
            // Conv, SiLU and the sums of squares of q and k.
            const float m0 = qk[0].step(), m1 = qk[1].step();
            if (has_v) s_v[vstep][v0] = cv.step();
            const double part = sum_wave_f64(static_cast<double>(m0 * m0) +
                                             static_cast<double>(m1 * m1));
            if (lane == 0) s_part[vec][wave & 1] = part;
            lds_barrier();

            {
                const float mean = static_cast<float>(
                    (s_part[vec][0] + s_part[vec][1]) / static_cast<double>(kD));
                const float inv = 1.0f / sqrtf(mean + a.l2_eps / static_cast<float>(kD));
                const float s2 = 1.0f / sqrtf(static_cast<float>(kD));
                s_qk[vec][e0] = (m0 * inv) * s2;
                s_qk[vec][e0 + 32] = (m1 * inv) * s2;
            }
            lds_barrier();

            // Decay, three Householder steps, read-out.
            const float x = alpha_in[0] + dt;
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            float g = slope * sp;
            if (a.decay_min < 0.0f) g = fminf(fmaxf(g, a.decay_min), 0.0f);
            const float decay = expf(g);
#pragma unroll
            for (int e = 0; e < kElems; ++e) row[e] = row[e] * decay;
#pragma unroll
            for (int s = 0; s < kR; ++s) {
                float k[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) k[e] = s_qk[1 + s][e * kSub + sub];
                float dot = row[0] * k[0];
#pragma unroll
                for (int e = 1; e < kElems; ++e) dot = fmaf(row[e], k[e], dot);
                dot = sb32::add_xor2f(sb32::add_xor1f(dot));
                const float b = 1.0f / (1.0f + expf(-beta_in[0][s]));
                const float delta = (s_v[s][j] - dot) * b;
#pragma unroll
                for (int e = 0; e < kElems; ++e) row[e] = fmaf(k[e], delta, row[e]);
            }
            if (a.out_q8 != nullptr) {
                float qdot = row[0] * s_qk[0][sub];
#pragma unroll
                for (int e = 1; e < kElems; ++e) qdot = fmaf(row[e], s_qk[0][e * kSub + sub], qdot);
                qdot = sb32::add_xor2f(sb32::add_xor1f(qdot));
                if (sub == 0) s_out[j] = qdot * a.scale;
            }
            lds_barrier();

            // Gate, RMSNorm over the head's 64 values, ssm_norm, Q8_1.  Wave 0
            // does this while the others start on the next token; s_out is
            // written again only after two more barriers.
            if (writes_out) {
                const float y0 = s_out[lane] * silu(g0[0]);
                const float y1 = s_out[32 + lane] * silu(g1[0]);
                const double sum = sum_wave_f64(static_cast<double>(y0 * y0) +
                                                static_cast<double>(y1 * y1));
                const float mean = static_cast<float>(sum / static_cast<double>(kDV));
                const float inv = 1.0f / sqrtf(mean + a.rms_eps);
                Q81* o = reinterpret_cast<Q81*>(a.out_q8) +
                         (static_cast<size_t>(first + c) * h + head) * 2;
                store_q81_lanes(o, (y0 * inv) * sn0);
                store_q81_lanes(o + 1, (y1 * inv) * sn1);
#pragma unroll
                for (int n = 0; n + 1 < MT; ++n) {
                    g0[n] = g0[n + 1];
                    g1[n] = g1[n + 1];
                }
            }
#pragma unroll
            for (int n = 0; n + 1 < MT; ++n) {
                alpha_in[n] = alpha_in[n + 1];
#pragma unroll
                for (int s = 0; s < kR; ++s) beta_in[n][s] = beta_in[n + 1][s];
            }
        }
    }

#pragma unroll
    for (int tap = 0; tap < kTail; ++tap) {
        a.conv_out[tap * channels + qk_ch] = qk[0].hist[tap];
        a.conv_out[tap * channels + qk_ch + 32] = qk[1].hist[tap];
        if (has_v) a.conv_out[tap * channels + v_ch] = cv.hist[tap];
    }
    float4* o = reinterpret_cast<float4*>(a.state_out + row_base) + sub;
#pragma unroll
    for (int c = 0; c < kElems / 4; ++c) {
        transpose4(row + 4 * c);
        o[c * 4] = make_float4(row[4 * c], row[4 * c + 1], row[4 * c + 2], row[4 * c + 3]);
    }
}

} // namespace

extern "C" {

int32_t my_hip_nano_gdp_core_f32(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* gate,
    const float* beta_lin,
    const float* alpha_lin,
    const float* conv_w,
    const float* conv_in,
    float*       conv_out,
    const float* a,
    const float* dt_b,
    const float* ssm_norm,
    const float* state_in,
    float*       state_out,
    uint8_t*     out_q8,
    int32_t      T,
    int32_t      h,
    float        l2_eps,
    float        decay_min,
    float        scale,
    float        rms_eps,
    void*        stream
) {
    if (q_raw == nullptr || k_raw == nullptr || v_raw == nullptr || beta_lin == nullptr ||
        alpha_lin == nullptr || conv_w == nullptr || conv_in == nullptr || conv_out == nullptr ||
        a == nullptr || dt_b == nullptr || state_in == nullptr || state_out == nullptr ||
        (out_q8 != nullptr && (gate == nullptr || ssm_norm == nullptr)) ||
        T <= 0 || h <= 0 || h > 256) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const CoreArgs args = {q_raw, k_raw, v_raw, gate, beta_lin, alpha_lin, conv_w, conv_in,
                           conv_out, a, dt_b, ssm_norm, state_in, state_out, out_q8, T, h,
                           l2_eps, decay_min, scale, rms_eps};
    const dim3 grid(h), block(256);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T == 1) hipLaunchKernelGGL((nano_gdp_core_kernel<1, false>), grid, block, 0, s, args);
    else if (T <= 4) hipLaunchKernelGGL((nano_gdp_core_kernel<4, false>), grid, block, 0, s, args);
    else if (T <= 8) hipLaunchKernelGGL((nano_gdp_core_kernel<8, false>), grid, block, 0, s, args);
    else hipLaunchKernelGGL((nano_gdp_core_kernel<8, true>), grid, block, 0, s, args);
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
