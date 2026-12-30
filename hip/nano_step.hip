// One hyper-connection step per launch.
//
// Between two layers the engine used to launch: add the two FFN halves, write
// the update into the three streams, then for each read: weighted sum,
// RMSNorm, Q8_1.  Each is a few microseconds of launch around well under a
// microsecond of work, and each re-reads what the previous one just stored.
// This kernel does all of it for one token in one workgroup: a thread keeps
// its 24 columns of every stream in registers from the update to the Q8_1
// blocks.
//
// The arithmetic and its order are those of nano_write_streams_kernel,
// nano_read_streams_kernel, rms_norm_vec4_kernel and quantize_q8_1_f32_kernel.

#include "kernels.h"
#include "nano_wave.h"

#include <hip/hip_runtime.h>

namespace {

using namespace nano_wave;

constexpr int kThreads = 128;  // 4 waves per token, one float4 per lane and pass
constexpr int kPasses = 6;
constexpr int kDim = 4 * kThreads * kPasses;  // 3072; the caller falls back for other widths
constexpr int kDim4 = kDim / 4;
constexpr int kStreams = 3;

struct StepRead {
    const float* w;     // kStreams read weights
    const float* norm;  // RMSNorm weight
    uint8_t*     q8;    // Q8_1 rows, or null
    float*       f32;   // F32 rows, or null
};

struct StepArgs {
    const float* streams;
    float*       out;       // written streams; may equal `streams`
    const float* mix;       // kStreams * kStreams, row = output stream
    const float* write_w;   // kStreams
    const float* update_a;
    const float* update_b;  // added to update_a when not null
    StepRead     read[2];
    float        eps;
};

__device__ __forceinline__ float4 axpy(float w, const float4 x, const float4 y) {
    return make_float4(fmaf(w, x.x, y.x), fmaf(w, x.y, y.y),
                       fmaf(w, x.z, y.z), fmaf(w, x.w, y.w));
}

__device__ __forceinline__ float4 scale(float w, const float4 x) {
    return make_float4(w * x.x, w * x.y, w * x.z, w * x.w);
}

// Marks `v` as used here, so its read is issued before any later work.  Left
// alone, the compiler moves reads down to their first use and a wave waits for
// VRAM several times in a row.
__device__ __forceinline__ void loaded(const float4& v) {
#if defined(SB32_GFX12_ASM)
    asm volatile("" : : "v"(v.x), "v"(v.y), "v"(v.z), "v"(v.w));
#endif
}

template <bool kWrite, int kReads>
__global__ void __launch_bounds__(kThreads) nano_step_kernel(const StepArgs a) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t row = static_cast<size_t>(t) * kDim;

    __shared__ float s_sum[2][4];

    float4 x[kStreams][kPasses];
    float4 u[kPasses], ub[kPasses], nw[2][kPasses];
    const float4* in = reinterpret_cast<const float4*>(a.streams + row * kStreams) + tid;

    float rw[2][kStreams];
#pragma unroll
    for (int r = 0; r < kReads; ++r) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) rw[r][s] = a.read[r].w[s];
    }
    float m[kStreams][kStreams], ww[kStreams];
    if constexpr (kWrite) {
#pragma unroll
        for (int o = 0; o < kStreams; ++o) {
            ww[o] = a.write_w[o];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) m[o][s] = a.mix[o * kStreams + s];
        }
    }

    // Issue every read before the first use.
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            x[s][p] = in[s * kDim4 + p * kThreads];
        }
    }
#pragma unroll
    for (int r = 0; r < kReads; ++r) {
        const float4* n = reinterpret_cast<const float4*>(a.read[r].norm) + tid;
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            nw[r][p] = n[p * kThreads];
        }
    }
    if constexpr (kWrite) {
        const float4* ua = reinterpret_cast<const float4*>(a.update_a + row) + tid;
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            u[p] = ua[p * kThreads];
        }
        if (a.update_b != nullptr) {
            const float4* b = reinterpret_cast<const float4*>(a.update_b + row) + tid;
#pragma unroll
            for (int p = 0; p < kPasses; ++p) {
                ub[p] = b[p * kThreads];
            }
        }
    }
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) loaded(x[s][p]);
#pragma unroll
        for (int r = 0; r < kReads; ++r) loaded(nw[r][p]);
        if constexpr (kWrite) loaded(u[p]);
    }

    if constexpr (kWrite) {
        float4* dst = reinterpret_cast<float4*>(a.out + row * kStreams) + tid;
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            float4 up = u[p];
            if (a.update_b != nullptr) {
                up = make_float4(up.x + ub[p].x, up.y + ub[p].y,
                                 up.z + ub[p].z, up.w + ub[p].w);
            }
            float4 v[kStreams];
#pragma unroll
            for (int o = 0; o < kStreams; ++o) {
                v[o] = scale(m[o][0], x[0][p]);
                v[o] = axpy(m[o][1], x[1][p], v[o]);
                v[o] = axpy(m[o][2], x[2][p], v[o]);
                v[o] = axpy(ww[o], up, v[o]);
            }
#pragma unroll
            for (int o = 0; o < kStreams; ++o) {
                x[o][p] = v[o];
                dst[o * kDim4 + p * kThreads] = v[o];
            }
        }
    }

    if constexpr (kReads > 0) {
        float4 y[2][kPasses];
#pragma unroll
        for (int r = 0; r < kReads; ++r) {
            const float w0 = rw[r][0], w1 = rw[r][1], w2 = rw[r][2];
            float partial = 0.0f;
#pragma unroll
            for (int p = 0; p < kPasses; ++p) {
                float4 v = scale(w0, x[0][p]);
                v = axpy(w1, x[1][p], v);
                v = axpy(w2, x[2][p], v);
                y[r][p] = v;
                partial = fmaf(v.x, v.x, partial);
                partial = fmaf(v.y, v.y, partial);
                partial = fmaf(v.z, v.z, partial);
                partial = fmaf(v.w, v.w, partial);
            }
            partial = sum_wave_16_to_1(partial);
            if ((tid & 31) == 0) s_sum[r][tid >> 5] = partial;
        }
        lds_barrier();
#pragma unroll
        for (int r = 0; r < kReads; ++r) {
            const float total = (s_sum[r][0] + s_sum[r][1]) + (s_sum[r][2] + s_sum[r][3]);
            const float inv = 1.0f / sqrtf(total / static_cast<float>(kDim) + a.eps);
            Q81* q = nullptr;
            if (a.read[r].q8 != nullptr) {
                q = reinterpret_cast<Q81*>(a.read[r].q8) +
                    static_cast<size_t>(t) * (kDim / 32) + (tid >> 3);
            }
            float4* f = nullptr;
            if (a.read[r].f32 != nullptr) {
                f = reinterpret_cast<float4*>(a.read[r].f32) +
                    static_cast<size_t>(t) * kDim4 + tid;
            }
#pragma unroll
            for (int p = 0; p < kPasses; ++p) {
                const float4 v = y[r][p], n = nw[r][p];
                const float4 o = make_float4(v.x * inv * n.x, v.y * inv * n.y,
                                             v.z * inv * n.z, v.w * inv * n.w);
                if (f != nullptr) f[p * kThreads] = o;
                if (q != nullptr) store_q81_vec4(q + p * (kThreads / 8), o);
            }
        }
    }
}

} // namespace

extern "C" {

// Optional write (`update_a` not null) followed by 0..2 reads (`readN_w` not
// null) of the written streams, for `m` tokens.
int32_t my_hip_nano_step_f32(
    const float* streams,
    float*       out,
    const float* mix,
    const float* write_w,
    const float* update_a,
    const float* update_b,
    const float* read0_w,
    const float* read0_norm,
    uint8_t*     read0_q8,
    float*       read0_f32,
    const float* read1_w,
    const float* read1_norm,
    uint8_t*     read1_q8,
    float*       read1_f32,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    float        eps,
    void*        stream
) {
    const bool write = update_a != nullptr;
    const int reads = read1_w != nullptr ? 2 : (read0_w != nullptr ? 1 : 0);
    if (streams == nullptr || m <= 0 || n_streams != kStreams || dim != kDim ||
        (!write && reads == 0) ||
        (write && (out == nullptr || mix == nullptr || write_w == nullptr)) ||
        (reads >= 1 && (read0_w == nullptr || read0_norm == nullptr)) ||
        (reads == 2 && read1_norm == nullptr)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    StepArgs a = {};
    a.streams = streams;
    a.out = out;
    a.mix = mix;
    a.write_w = write_w;
    a.update_a = update_a;
    a.update_b = update_b;
    a.read[0] = {read0_w, read0_norm, read0_q8, read0_f32};
    a.read[1] = {read1_w, read1_norm, read1_q8, read1_f32};
    a.eps = eps;
    const dim3 grid(m), block(kThreads);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (write) {
        if (reads == 0) hipLaunchKernelGGL((nano_step_kernel<true, 0>), grid, block, 0, s, a);
        else if (reads == 1) hipLaunchKernelGGL((nano_step_kernel<true, 1>), grid, block, 0, s, a);
        else hipLaunchKernelGGL((nano_step_kernel<true, 2>), grid, block, 0, s, a);
    } else {
        if (reads == 1) hipLaunchKernelGGL((nano_step_kernel<false, 1>), grid, block, 0, s, a);
        else hipLaunchKernelGGL((nano_step_kernel<false, 2>), grid, block, 0, s, a);
    }
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
