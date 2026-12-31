// Fetches code and data ahead of their use on RDNA4.
//
// A kernel that follows a large weight product finds the instruction cache
// empty: every new line of its code then waits for VRAM, one after the other,
// which costs a short kernel more than its work.  The prefetch instructions do
// nothing until the kernel sets MODE.SCALAR_PREFETCH_EN (bit 24), and the
// driver leaves that off, together with the prefetch in the kernel descriptor.
#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace swik_prefetch {

constexpr int kLine = 128;  // bytes
constexpr int kLines = 32;  // most lines of one instruction

// The next `Lines` lines of code from here on.  Call it first in the kernel.
// Never ask for more lines than the kernel has.
template <int Lines, int From = 0>
__device__ __forceinline__ void code_more() {
#if (defined(__gfx1200__) || defined(__gfx1201__)) && !defined(EMU)
    if constexpr (From < Lines) {
        constexpr int n = Lines - From < kLines ? Lines - From : kLines;
        asm volatile("s_prefetch_inst_pc_rel %0, null, %1" : : "n"(From * kLine), "n"(n - 1));
        code_more<Lines, From + kLines>();
    }
#endif
}

// The same as the first call of a kernel, which also turns prefetch on.
template <int Lines>
__device__ __forceinline__ void code() {
#if (defined(__gfx1200__) || defined(__gfx1201__)) && !defined(EMU)
    asm volatile("s_setreg_imm32_b32 hwreg(1, 24, 1), 1");
#endif
    code_more<Lines>();
}

// 4 KB of data, into the L2 cache.  `p` is the same in the whole wave, and the
// kernel has called code().
__device__ __forceinline__ void data(const void* p) {
#if (defined(__gfx1200__) || defined(__gfx1201__)) && !defined(EMU)
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint64_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32)));
    const uint64_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a)));
    asm volatile("s_prefetch_data %0, 0, null, 31" : : "s"((hi << 32) | lo));
#endif
}

} // namespace swik_prefetch
