// Weight products of Glimmer's single-token decode: one kernel for every matrix,
// with up to four matrices that read the same activations in one launch.
#include "kernels.h"

#include <hip/hip_runtime.h>
#include <stdlib.h>

#include "glimmer_rows.h"
#include "quant_gemv.h"

namespace {

struct Parts {
    SwikGemvPart p[4];
    int32_t count;
};

__device__ __forceinline__ float any_row(
    int32_t qt, const glimmer::X* x, const uint8_t* w, int row, int k, const uint64_t* lut
) {
    using glimmer::kLanes8;
    // Unrolled as far as the registers of 16 waves per SIMD allow.
    switch (qt) {
        case 8: return glimmer::row<8, 4>(x, w, row, k, lut);
        case 10: return glimmer::row<10, 4>(x, w, row, k, lut);
        case 11: return glimmer::row<11, 4>(x, w, row, k, lut);
        case 12: return glimmer::row<12, 1>(x, w, row, k, lut);
        case 16: return glimmer::row<16, 2>(x, w, row, k, lut);
        case 17: return glimmer::row<17, 2>(x, w, row, k, lut);
        case 18: return glimmer::row<18, 2>(x, w, row, k, lut);
        case 21: return glimmer::row<21, 2>(x, w, row, k, lut);
        case 22: return glimmer::row<22, 2>(x, w, row, k, lut);
        case 23: return glimmer::row<23, 1>(x, w, row, k, lut);
        case 42: return glimmer::row<42, 8>(x, w, row, k, lut);
        case 50: return glimmer::row<50, 4>(x, w, row, k, lut);
        case 12 + kLanes8: return glimmer::row<12 + kLanes8, 4>(x, w, row, k, lut);
        case 23 + kLanes8: return glimmer::row<23 + kLanes8, 4>(x, w, row, k, lut);
        default: return 0.0f;
    }
}

constexpr bool known_type(int32_t qt) {
    switch (qt) {
        case 8: case 10: case 11: case 12: case 16: case 17: case 18: case 21: case 22: case 23: case 42: case 50: return true;
        default: return false;
    }
}

} // namespace

// Eight rows per workgroup; the workgroups of one matrix follow those of the
// matrix before it.
__global__ __launch_bounds__(256) void glimmer_gemv_kernel(
    const glimmer::X* __restrict__ x, Parts parts, int32_t k, uint64_t* progress
) {
    __shared__ uint64_t lut[1024];
    swik_prefetch::code<16>();
    int group = blockIdx.x, m = 0;
    while (m + 1 < parts.count && group >= (parts.p[m].n + 7) / 8) group -= (parts.p[m++].n + 7) / 8;
    const SwikGemvPart p = parts.p[m];
    if (threadIdx.x == 0 && progress) {
        const uint64_t row_bytes = static_cast<uint64_t>(k / (32 * sb32::block_subs(glimmer::base_type(p.qt)))) * sb32::block_bytes(glimmer::base_type(p.qt));
        __hip_atomic_store(progress, p.at + group * 8 * row_bytes, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    sb32::fill_lut(p.qt, lut);
    sb32::gemv_barrier();
    const int row = group * 8 + (threadIdx.x >> 5);
    if (row >= p.n) return;
    const float v = any_row(p.qt, x, p.w, row, k, lut);
    if ((threadIdx.x & 31) == 0) p.y[row] = v;
}

namespace {

// The warmer.  All in bytes of weights, except the groups.  A few workgroups
// that touch one word per cache line are enough; more of them take VRAM away
// from decode, whose small kernels wait for single reads.
constexpr uint64_t kWarmPiece  = 8192;           // one wave, one word per 256 bytes
constexpr uint64_t kWarmNear   = 3'000'000;      // start on a launch when decode is this close to it
constexpr uint64_t kWarmMost   = 60'000'000;     // of one launch, what the last-level cache holds
constexpr uint64_t kWarmLead   = 1'000'000;      // how far ahead of decode to go on when it has caught up

// The words of `state`: how far decode has read, a sink, and from kWarmCursors
// on how far each launch is warmed.
constexpr int kWarmCursors = 8;

__device__ __forceinline__ uint64_t first_lane(uint64_t v) {
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ uint64_t load_word(const uint64_t* p) { // one lane reads for the wave
    uint64_t v = 0;
    if ((threadIdx.x & 31) == 0) v = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return first_lane(v);
}

} // namespace

__global__ __launch_bounds__(256) void glimmer_warm_reset_kernel(uint64_t* state, int32_t words) {
    for (int i = threadIdx.x; i < words; i += 256) state[i] = 0;
}

__global__ __launch_bounds__(256) void glimmer_warm_kernel(const SwikWarmLaunch* plan, int32_t count, uint64_t* state) {
    const int lane = threadIdx.x & 31;
    uint32_t junk = 0;
    for (int m = 1; m < count; ++m) {
        const uint64_t start = plan[m].at, end = plan[m].bytes < kWarmMost ? plan[m].bytes : kWarmMost;
        const uint64_t prev = plan[m - 1].at, prev_bytes = plan[m - 1].bytes;
        uint64_t* cursor = state + kWarmCursors + m;
        for (int idle = 0;; ++idle) {
            const uint64_t at = load_word(state);
            if (at + kWarmNear >= start) break;
            // The launch before is all in the cache, and decode is at it.
            if (at + kWarmNear >= prev && load_word(cursor - 1) >= prev_bytes) break;
            if (idle > 200000) return; // decode does not run
            __builtin_amdgcn_s_sleep(1);
        }
        while (true) {
            uint64_t c = 0, at = 0;
            if (lane == 0) {
                c = __hip_atomic_fetch_add(cursor, kWarmPiece, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                at = __hip_atomic_load(state, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            c = first_lane(c);
            at = first_lane(at);
            if (c >= end) break;
            if (start + c < at) { // decode is past this piece: go on ahead of it
                if (lane == 0) __hip_atomic_fetch_max(cursor, at - start + kWarmLead, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                continue;
            }
            int i = 0;
            while (i < 3 && c >= plan[m].size[i]) c -= plan[m].size[i++];
            if (c + kWarmPiece > plan[m].size[i]) continue;
            junk ^= *reinterpret_cast<const uint32_t*>(plan[m].w[i] + c + lane * 256);
        }
    }
    if (junk == 0x9E3779B9u) state[1] = junk; // keeps the loads
}

// The input of a step from pinned host memory: the position, for a tree the
// depths and masks of its 16 tokens, and the embedding rows.
__global__ __launch_bounds__(256) void glimmer_step_input_kernel(
    const int32_t* host_ints, const float* host_x, int32_t* d_pos, int32_t* d_depths, int32_t* d_masks, float* x, int32_t n
) {
    const int t = blockIdx.x * 256 + threadIdx.x, i = t * 4;
    if (i < n) *reinterpret_cast<float4*>(x + i) = *reinterpret_cast<const float4*>(host_x + i);
    if (t == 0) *d_pos = *host_ints;
    if (d_depths && t < 16) {
        d_depths[t] = host_ints[1 + t];
        d_masks[t] = host_ints[17 + t];
    }
}

extern "C" int32_t my_hip_glimmer_step_input(
    const int32_t* host_ints, const float* host_x, int32_t* d_pos, int32_t* d_depths, int32_t* d_masks, float* x, int32_t n,
    void* stream
) {
    if (n <= 0 || n % 4 != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_step_input_kernel, dim3((n + 1023) / 1024), dim3(256), 0, static_cast<hipStream_t>(stream),
        host_ints, host_x, d_pos, d_depths, d_masks, x, n
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_gemv_q8_1_f32(
    const uint8_t* x_q8_1, const SwikGemvPart* parts, int32_t count, int32_t lanes8, int32_t k, uint64_t* progress, void* stream
) {
    if (count < 1 || count > 4 || k <= 0) return static_cast<int32_t>(hipErrorInvalidValue);
    Parts a = {};
    a.count = count;
    int groups = 0;
    for (int i = 0; i < count; ++i) {
        a.p[i] = parts[i];
        const int elems = 32 * sb32::block_subs(a.p[i].qt);
        if (!known_type(a.p[i].qt) || a.p[i].n <= 0 || k % elems != 0) return static_cast<int32_t>(hipErrorInvalidValue);
        if (lanes8 && (a.p[i].qt == 12 || a.p[i].qt == 23)) a.p[i].qt += glimmer::kLanes8;
        groups += (a.p[i].n + 7) / 8;
    }
    hipLaunchKernelGGL(
        glimmer_gemv_kernel, dim3(groups), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const glimmer::X*>(x_q8_1), a, k, progress
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_warm(
    const SwikWarmLaunch* plan, int32_t count, uint64_t* state, int32_t groups, void* stream
) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(glimmer_warm_reset_kernel, dim3(1), dim3(256), 0, s, state, kWarmCursors + count);
    hipLaunchKernelGGL(glimmer_warm_kernel, dim3(groups), dim3(256), 0, s, plan, count, state);
    return static_cast<int32_t>(hipGetLastError());
}

// Waits, then writes the time (the clock ticks at 100 MHz).
__global__ void glimmer_wait_kernel(uint64_t* end, uint64_t ticks) {
    const auto now = []() __attribute__((always_inline)) -> uint64_t { return __builtin_amdgcn_s_sendmsg_rtnl(0x83); };
    const uint64_t t0 = now();
    while (now() - t0 < ticks) __builtin_amdgcn_s_sleep(16);
    if (threadIdx.x == 0) *end = now();
}

// Whether each of two streams can run a kernel while the other one runs one.
// Streams that share a hardware queue wait for each other, and queues that share
// a compute pipe take turns of more than a millisecond.  `scratch` holds two words.
extern "C" int32_t my_hip_streams_side_by_side(void* first, void* second, uint64_t* scratch, int32_t* yes) {
    *yes = 1;
    for (int t = 0; t < 10 && *yes; ++t) {
        hipStream_t a = static_cast<hipStream_t>(t % 2 ? second : first);
        hipStream_t b = static_cast<hipStream_t>(t % 2 ? first : second);
        hipLaunchKernelGGL(glimmer_wait_kernel, dim3(1), dim3(32), 0, a, scratch, 100000ull);
        (void)hipStreamQuery(a); // sends the launch
        hipLaunchKernelGGL(glimmer_wait_kernel, dim3(1), dim3(32), 0, b, scratch + 1, 1ull);
        hipError_t e = hipStreamSynchronize(b);
        if (e == hipSuccess) e = hipStreamSynchronize(a);
        uint64_t end[2] = {};
        if (e == hipSuccess) e = hipMemcpy(end, scratch, sizeof(end), hipMemcpyDeviceToHost);
        if (e != hipSuccess) return static_cast<int32_t>(e);
        if (t > 1) *yes = end[1] < end[0]; // the first launches on a stream are slow
    }
    return static_cast<int32_t>(hipSuccess);
}
