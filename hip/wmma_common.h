// Shared pieces of the RDNA4 cooperative-matrix (WMMA) kernels.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace wmma {

typedef uint32_t U32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 F16x8 __attribute__((ext_vector_type(8)));
typedef float    F32x8 __attribute__((ext_vector_type(8)));
typedef int8_t   I8x8 __attribute__((ext_vector_type(8)));
typedef int32_t  I32x8 __attribute__((ext_vector_type(8)));

// A value the optimizer cannot see through. As the 32-bit offset of an address
// it keeps the uniform part of that address in scalar registers, instead of a
// 64-bit vector add and two vector registers per access.
__device__ __forceinline__ uint32_t opaque(uint32_t v) {
#if defined(__AMDGCN__)
    __asm__("" : "+v"(v));
#endif
    return v;
}

// VRAM pointer from an address stored in a table. Without the address space the
// compiler emits flat loads, which also occupy the LDS path.
__device__ __forceinline__ const uint8_t* vram_ptr(uint64_t address) {
#if defined(__AMDGCN__)
    return (const uint8_t*)reinterpret_cast<const __attribute__((address_space(1))) uint8_t*>(address);
#else
    return reinterpret_cast<const uint8_t*>(address);
#endif
}

// Workgroup barrier in two halves, for data exchanged through LDS only.
// `arrive` orders this wave's earlier LDS accesses and signals. `wait` returns
// once every wave of the group has arrived. Work placed between the two runs
// while the other waves catch up; it must not touch LDS that they still use.
// Neither half waits for VRAM or drops a cache, unlike __syncthreads().
__device__ __forceinline__ void barrier_arrive() {
#if defined(__AMDGCN__) && (defined(__gfx1200__) || defined(__gfx1201__))
    // Spelled out instead of a "local" release fence: some LLVM versions leave
    // the LDS wait out of that fence on gfx12 (fixed in llvm-project #159282).
    __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
#endif
}

__device__ __forceinline__ void barrier_wait() {
#if defined(__AMDGCN__) && (defined(__gfx1200__) || defined(__gfx1201__))
    __builtin_amdgcn_s_barrier_wait(-1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void lds_barrier() {
    barrier_arrive();
    barrier_wait();
}

// acc[m][n] += sum_k a[m][k] * b[n][k], 16 x 16 outputs, 16 k values.
// Lane 16 * h + r holds row r of a and b, values 8 * h .. 8 * h + 7, and the
// outputs [8 * h + e][r].
__device__ __forceinline__ F32x8 step_f16(F16x8 a, F16x8 b, F32x8 acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#else
    (void)a; (void)b;
    return acc;
#endif
}

__device__ __forceinline__ I32x8 step_i8(I8x8 a, I8x8 b, I32x8 acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, false);
#else
    (void)a; (void)b;
    return acc;
#endif
}

} // namespace wmma
