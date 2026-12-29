// PC-probe helpers: pinned host memory and the GPU -> CPU -> GPU flag
// round-trip kernel.
//
// The flags are in host-mapped pinned memory. The GPU uses system-scope
// release/acquire atomics instead of hipStreamWriteValue/hipStreamWaitValue,
// which ROCm reports do not order data and the flag correctly.

#include "kernels.h"

#include <hip/hip_runtime.h>
#include <stdint.h>

// flags[0] is the GPU -> CPU request and flags[32] (128 bytes later) is the
// CPU -> GPU reply. Keeping them in different cache lines avoids false
// sharing between the GPU's write and the CPU's poll/write.
__global__ void swik_probe_roundtrip_kernel(int32_t* flags, int32_t iters) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    for (int32_t i = 0; i < iters; ++i) {
        __hip_atomic_store(&flags[0], i + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        int32_t r;
        do {
            r = __hip_atomic_load(&flags[32], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        } while (r != i + 1 && r != -1);
        if (r == -1) {
            break;
        }
    }
}

extern "C" {

int32_t my_hip_host_malloc(void** ptr_out, size_t bytes, int32_t mapped) {
    if (!ptr_out) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    *ptr_out = nullptr;
    hipError_t err = hipHostMalloc(ptr_out, bytes, mapped ? hipHostMallocMapped : 0);
    if (err != hipSuccess && mapped) {
        // Some systems do not grant mapped allocations; a plain pinned
        // allocation is still useful for the staging path.
        err = hipHostMalloc(ptr_out, bytes, 0);
    }
    return static_cast<int32_t>(err);
}

int32_t my_hip_host_free(void* ptr) {
    if (!ptr) {
        return static_cast<int32_t>(hipSuccess);
    }
    return static_cast<int32_t>(hipHostFree(ptr));
}

int32_t my_hip_host_get_device_pointer(void** dev_ptr_out, void* host_ptr) {
    if (!dev_ptr_out || !host_ptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipHostGetDevicePointer(dev_ptr_out, host_ptr, 0));
}

int32_t my_hip_probe_roundtrip_launch(void* flags_dev, int32_t iters, void* stream) {
    hipLaunchKernelGGL(
        swik_probe_roundtrip_kernel,
        dim3(1),
        dim3(1),
        0,
        static_cast<hipStream_t>(stream),
        static_cast<int32_t*>(flags_dev),
        iters
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
