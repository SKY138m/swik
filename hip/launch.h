// Kernel launches that may run beside the launches before them.
//
// Every ordinary launch waits until all earlier launches of its stream have
// ended.  hipExtLaunchKernel with hipExtAnyOrderLaunch leaves that wait out of
// the packet: the kernel starts next to whatever is running, and the next
// ordinary launch waits for both.
//
// Include this after <hip/hip_runtime.h> and every other header.  It replaces
// hipLaunchKernelGGL for the rest of the file: a launch leaves out the wait
// only when the host asked for it with my_hip_beside_next(stream) right before.
#pragma once

#include <hip/hip_runtime.h>

#include <stdint.h>

// True once after my_hip_beside_next(stream); counts the other launches.
extern "C" int32_t my_hip_take_beside(void* stream);

#if defined(EMU)

// The emulator starts such launches in a shuffled order (see runtime.cc).
#undef hipLaunchKernelGGL
#define hipLaunchKernelGGL(...) (emu::beside_aware = true, emu_launch(__VA_ARGS__))

// A launch on a stream of its own that waits for launches of other streams.
#define SWIK_LAUNCH_APART(...) emu_launch_apart(__VA_ARGS__)

#else

#include <tuple>
#include <utility>

namespace swik_launch {

template <class Tuple, size_t... I>
inline void beside(
    const void* kernel, const dim3& grid, const dim3& block, size_t lds, hipStream_t stream,
    Tuple& args, std::index_sequence<I...>
) {
    void* ptrs[] = {const_cast<void*>(static_cast<const void*>(&std::get<I>(args)))...};
    // The status is also kept for hipGetLastError(), which every caller reads.
    (void)hipExtLaunchKernel(
        kernel, grid, block, ptrs, lds, stream, nullptr, nullptr, hipExtAnyOrderLaunch);
}

template <class... P, class... A>
inline void beside(
    void (*kernel)(P...), const dim3& grid, const dim3& block, size_t lds, hipStream_t stream,
    const A&... a
) {
    std::tuple<std::remove_cv_t<P>...> args(static_cast<std::remove_cv_t<P>>(a)...);
    beside(reinterpret_cast<const void*>(kernel), grid, block, lds, stream, args,
           std::index_sequence_for<P...>{});
}

} // namespace swik_launch

#undef hipLaunchKernelGGL
#define hipLaunchKernelGGL(kernel, grid, block, lds, stream, ...)                          \
    do {                                                                                   \
        if (my_hip_take_beside(stream)) {                                                  \
            swik_launch::beside(kernel, grid, block, lds, stream, __VA_ARGS__);            \
        } else {                                                                           \
            kernel<<<grid, block, lds, stream>>>(__VA_ARGS__);                             \
        }                                                                                  \
    } while (0)

#define SWIK_LAUNCH_APART(kernel, grid, block, stream, ...) \
    kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)

#endif
