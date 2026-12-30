// Weight products of Glimmer's single-token decode: one kernel for every matrix,
// with up to four matrices that read the same activations in one launch.
#include "kernels.h"

#include <hip/hip_runtime.h>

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
    const glimmer::X* __restrict__ x, Parts parts, int32_t k
) {
    __shared__ uint64_t lut[1024];
    swik_prefetch::code<16>();
    int group = blockIdx.x, m = 0;
    while (m + 1 < parts.count && group >= (parts.p[m].n + 7) / 8) group -= (parts.p[m++].n + 7) / 8;
    const SwikGemvPart p = parts.p[m];
    sb32::fill_lut(p.qt, lut);
    sb32::gemv_barrier();
    const int row = group * 8 + (threadIdx.x >> 5);
    if (row >= p.n) return;
    const float v = any_row(p.qt, x, p.w, row, k, lut);
    if ((threadIdx.x & 31) == 0) p.y[row] = v;
}

// The position and the embedding row of a step, from pinned host memory.
__global__ __launch_bounds__(256) void glimmer_step_input_kernel(
    const int32_t* host_pos, const float* host_x, int32_t* d_pos, float* x, int32_t n
) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i < n) *reinterpret_cast<float4*>(x + i) = *reinterpret_cast<const float4*>(host_x + i);
    if (i == 0) *d_pos = *host_pos;
}

extern "C" int32_t my_hip_glimmer_step_input(
    const int32_t* host_pos, const float* host_x, int32_t* d_pos, float* x, int32_t n, void* stream
) {
    if (n <= 0 || n % 4 != 0) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        glimmer_step_input_kernel, dim3((n + 1023) / 1024), dim3(256), 0, static_cast<hipStream_t>(stream),
        host_pos, host_x, d_pos, x, n
    );
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t my_hip_glimmer_gemv_q8_1_f32(
    const uint8_t* x_q8_1, const SwikGemvPart* parts, int32_t count, int32_t lanes8, int32_t k, void* stream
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
        reinterpret_cast<const glimmer::X*>(x_q8_1), a, k
    );
    return static_cast<int32_t>(hipGetLastError());
}
