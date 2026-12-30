// Activation and Q8_K quantizer of the Nano experts, shared by the kernels
// that apply them.
#pragma once

#include "nano_wave.h"

namespace nano_wave {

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

} // namespace nano_wave
