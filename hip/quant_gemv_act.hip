// Quantized matrix x Q8_1 activations, then relu(16 tanh(x / 16))^2 and Q8_1.
//
// A workgroup owns the 32 rows of one Q8_1 block: eight waves with four rows
// each leave them in LDS and the first waves quantize them.  Same bits as
// quant_gemv_kernel followed by nano_act_kernel.

#include "kernels.h"
#include "nano_act.h"
#include "quant_gemv.h"

#include "launch.h"

namespace {

using namespace nano_wave;
using namespace sb32;

constexpr int kRows = 32;

template <int QT, int MT>
__global__ __launch_bounds__(256) void quant_gemv_act_kernel(
    const Q81* __restrict__     x,
    const uint8_t* __restrict__ w,
    uint8_t* __restrict__       out,
    int32_t                     m,
    int32_t                     n,
    int32_t                     k
) {
    __shared__ uint64_t s_lut[lut_bytes(QT) ? lut_bytes(QT) / 8 : 1];
    __shared__ float4 s_val[MT][kRows / 4];
    if constexpr (lut_bytes(QT) != 0) {
        fill_lut(QT, s_lut);
        gemv_barrier();
    }
    const int m0 = static_cast<int>(blockIdx.y) * MT;
    const int count = m - m0 < MT ? m - m0 : MT;
    const int block0 = static_cast<int>(blockIdx.x) * kRows;
    const int wave = threadIdx.x >> 5;
    const auto store = [&](int t, int row, float v) {
        reinterpret_cast<float*>(s_val[t])[row - block0] = v;
    };
    gemv_rows_to<QT, MT, 2>(
        store, x, w, m0, count, n, k, block0 + wave * (kRows / 8), kRows / 8, s_lut);
    gemv_barrier();
    // Eight lanes quantize the block of one token.
    const int t = threadIdx.x >> 3;
    if (t < count) {
        Q81* o = reinterpret_cast<Q81*>(out) + static_cast<size_t>(m0 + t) * (n / kRows) + blockIdx.x;
        store_q81_vec4(o, relu_sqr4(s_val[t][threadIdx.x & 7]));
    }
}

template <int MT>
int32_t launch(
    const Q81* x, const uint8_t* w, uint8_t* out, int32_t qt, int32_t m, int32_t n, int32_t k,
    hipStream_t s
) {
    const dim3 grid(n / kRows, (m + MT - 1) / MT), block(256);
    switch (qt) {
#define SWIK_GEMV_CASE(QT) \
        case QT: hipLaunchKernelGGL((quant_gemv_act_kernel<QT, MT>), grid, block, 0, s, x, w, out, m, n, k); break;
        SWIK_GEMV_CASE(kQ8_0)
        SWIK_GEMV_CASE(kQ2_0)
        SWIK_GEMV_CASE(kQ2_K)
        SWIK_GEMV_CASE(kQ3_K)
        SWIK_GEMV_CASE(kQ4_K)
        SWIK_GEMV_CASE(kIQ1_S)
        SWIK_GEMV_CASE(kIQ1_M)
        SWIK_GEMV_CASE(kIQ2_XXS)
        SWIK_GEMV_CASE(kIQ2_XS)
        SWIK_GEMV_CASE(kIQ2_S)
        SWIK_GEMV_CASE(kIQ3_XXS)
        SWIK_GEMV_CASE(kIQ3_S)
        SWIK_GEMV_CASE(kIQ4_XS)
        SWIK_GEMV_CASE(kRP2_IQ1)
#undef SWIK_GEMV_CASE
        default: return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipGetLastError());
}

} // namespace

extern "C" {

int32_t my_hip_quant_gemv_act_q8_1(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    uint8_t*       out_q8_1,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
) {
    if (x_q8_1 == nullptr || w == nullptr || out_q8_1 == nullptr || m <= 0 || n <= 0 ||
        n % kRows != 0 || k <= 0 || block_bytes(ggml_type) <= 0 ||
        k % (32 * block_subs(ggml_type)) != 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const Q81* x = reinterpret_cast<const Q81*>(x_q8_1);
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (m == 1) return launch<1>(x, w, out_q8_1, ggml_type, m, n, k, s);
    if (m <= 4) return launch<4>(x, w, out_q8_1, ggml_type, m, n, k, s);
    return launch<8>(x, w, out_q8_1, ggml_type, m, n, k, s);
}

} // extern "C"
