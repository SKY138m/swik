// Thin C-ABI wrapper around HIP runtime APIs for Rust FFI.
#include "kernels.h"

#include <hip/hip_runtime.h>
#include <string.h>

extern "C" {

const char* my_hip_error_string(int32_t err) {
    return hipGetErrorString(static_cast<hipError_t>(err));
}

int32_t my_hip_device_count(int32_t* count_out) {
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err == hipSuccess && count_out) {
        *count_out = static_cast<int32_t>(count);
    }
    return static_cast<int32_t>(err);
}

int32_t my_hip_set_device(int32_t device_id) {
    return static_cast<int32_t>(hipSetDevice(device_id));
}

int32_t my_hip_mem_free(size_t* free_bytes_out) {
    size_t total = 0;
    return static_cast<int32_t>(hipMemGetInfo(free_bytes_out, &total));
}

int32_t my_hip_wmma_gfx12_supported() {
    static int32_t cached = -1;
    if (cached < 0) {
        int dev = 0;
        hipDeviceProp_t prop;
        memset(&prop, 0, sizeof(prop));
        int32_t ok = 0;
        if (hipGetDevice(&dev) == hipSuccess &&
            hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            ok = (strncmp(prop.gcnArchName, "gfx1200", 7) == 0 ||
                  strncmp(prop.gcnArchName, "gfx1201", 7) == 0) ? 1 : 0;
        }
        cached = ok;
    }
    return cached;
}

int32_t my_hip_pci_bus_id(int32_t device_id, char* buf, int32_t len) {
    return static_cast<int32_t>(hipDeviceGetPCIBusId(buf, len, device_id));
}

int32_t my_hip_device_info(
    int32_t  device_id,
    char*    name_buf,
    size_t   name_buf_len,
    char*    arch_buf,
    size_t   arch_buf_len,
    size_t*  total_mem_bytes_out,
    int32_t* warp_size_out
) {
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, device_id);
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    if (name_buf && name_buf_len > 0) {
        strncpy(name_buf, prop.name, name_buf_len - 1);
        name_buf[name_buf_len - 1] = '\0';
    }
    if (arch_buf && arch_buf_len > 0) {
        strncpy(arch_buf, prop.gcnArchName, arch_buf_len - 1);
        arch_buf[arch_buf_len - 1] = '\0';
    }
    if (total_mem_bytes_out) {
        *total_mem_bytes_out = prop.totalGlobalMem;
    }
    if (warp_size_out) {
        *warp_size_out = static_cast<int32_t>(prop.warpSize);
    }
    return static_cast<int32_t>(hipSuccess);
}

int32_t my_hip_device_cu_count(int32_t device_id, int32_t* cu_out) {
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, device_id);
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    if (cu_out) {
        *cu_out = static_cast<int32_t>(prop.multiProcessorCount);
    }
    return static_cast<int32_t>(hipSuccess);
}

int32_t my_hip_versions(int32_t* runtime_out, int32_t* driver_out) {
    int rt = 0, drv = 0;
    hipError_t err = hipRuntimeGetVersion(&rt);
    if (err == hipSuccess) {
        err = hipDriverGetVersion(&drv);
    }
    if (err == hipSuccess) {
        if (runtime_out) *runtime_out = rt;
        if (driver_out) *driver_out = drv;
    }
    return static_cast<int32_t>(err);
}

int32_t my_hip_event_synchronize(void* event) {
    if (!event) {
        return static_cast<int32_t>(hipSuccess);
    }
    return static_cast<int32_t>(hipEventSynchronize(static_cast<hipEvent_t>(event)));
}

// Returns 0 when the event is complete, 1 when it is not ready yet, and a
// negative HIP error code otherwise.
int32_t my_hip_event_query(void* event) {
    if (!event) {
        return 0;
    }
    const hipError_t err = hipEventQuery(static_cast<hipEvent_t>(event));
    if (err == hipSuccess) {
        return 0;
    }
    if (err == hipErrorNotReady) {
        return 1;
    }
    return -static_cast<int32_t>(err);
}

int32_t my_hip_malloc(void** ptr_out, size_t bytes) {
    return static_cast<int32_t>(hipMalloc(ptr_out, bytes));
}

// Wait for the device, report the bytes the default memory pool holds, then
// trim it to `keep` bytes.  A diagnostic: hipMalloc memory is not pool memory
// unless the runtime routes it through the pool.
int32_t my_hip_trim_default_pool(size_t keep, size_t* reserved_before_out) {
    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    int device = 0;
    err = hipGetDevice(&device);
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipMemPool_t pool;
    err = hipDeviceGetDefaultMemPool(&pool, device);
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    uint64_t reserved = 0;
    err = hipMemPoolGetAttribute(pool, hipMemPoolAttrReservedMemCurrent, &reserved);
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    if (reserved_before_out) {
        *reserved_before_out = static_cast<size_t>(reserved);
    }
    return static_cast<int32_t>(hipMemPoolTrimTo(pool, keep));
}

int32_t my_hip_free(void* ptr) {
    if (!ptr) {
        return static_cast<int32_t>(hipSuccess);
    }
    return static_cast<int32_t>(hipFree(ptr));
}

int32_t my_hip_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes, void* stream) {
    if (bytes == 0) {
        return static_cast<int32_t>(hipSuccess);
    }
    if (stream) {
        return static_cast<int32_t>(
            hipMemcpyAsync(dst_dev, src_host, bytes, hipMemcpyHostToDevice, static_cast<hipStream_t>(stream))
        );
    }
    return static_cast<int32_t>(hipMemcpy(dst_dev, src_host, bytes, hipMemcpyHostToDevice));
}

int32_t my_hip_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes, void* stream) {
    if (bytes == 0) {
        return static_cast<int32_t>(hipSuccess);
    }
    if (stream) {
        return static_cast<int32_t>(
            hipMemcpyAsync(dst_host, src_dev, bytes, hipMemcpyDeviceToHost, static_cast<hipStream_t>(stream))
        );
    }
    return static_cast<int32_t>(hipMemcpy(dst_host, src_dev, bytes, hipMemcpyDeviceToHost));
}

int32_t my_hip_memcpy_d2d(void* dst_dev, const void* src_dev, size_t bytes, void* stream) {
    if (bytes == 0) {
        return static_cast<int32_t>(hipSuccess);
    }
    if (stream) {
        return static_cast<int32_t>(
            hipMemcpyAsync(dst_dev, src_dev, bytes, hipMemcpyDeviceToDevice, static_cast<hipStream_t>(stream))
        );
    }
    return static_cast<int32_t>(hipMemcpy(dst_dev, src_dev, bytes, hipMemcpyDeviceToDevice));
}

// ROCm shares its few hardware queues among all ordinary streams and hands them
// out anew while they are in use.  Streams of another priority have queues of
// their own, so this one never sits behind a launch that waits for it.
int32_t my_hip_stream_create_apart(void** stream_out) {
    int least = 0, greatest = 0;
    hipError_t err = hipDeviceGetStreamPriorityRange(&least, &greatest);
    if (err != hipSuccess) return static_cast<int32_t>(err);
    if (greatest >= 0) return static_cast<int32_t>(hipErrorNotSupported);
    return static_cast<int32_t>(
        hipStreamCreateWithPriority(reinterpret_cast<hipStream_t*>(stream_out), 0, greatest));
}

int32_t my_hip_stream_create(void** stream_out) {
    hipStream_t s = nullptr;
    hipError_t err = hipStreamCreate(&s);
    if (err == hipSuccess && stream_out) {
        *stream_out = static_cast<void*>(s);
    }
    return static_cast<int32_t>(err);
}

int32_t my_hip_stream_destroy(void* stream) {
    if (!stream) {
        return static_cast<int32_t>(hipSuccess);
    }
    return static_cast<int32_t>(hipStreamDestroy(static_cast<hipStream_t>(stream)));
}

// Launches that may run beside earlier ones (see launch.h).  The host asks for
// it right before the launch; the state belongs to the calling thread.
namespace {
thread_local void*    t_beside_stream = nullptr;
thread_local bool     t_beside_next = false;
thread_local uint64_t t_ordered = 0;
} // namespace

// Track `stream` and let its next launch start without waiting for the
// launches queued since the last ordinary one.
void my_hip_beside_next(void* stream) {
    t_beside_stream = stream;
    t_beside_next = true;
}

void my_hip_beside_cancel() {
    t_beside_next = false;
}

int32_t my_hip_take_beside(void* stream) {
    if (stream != t_beside_stream) return 0;
    if (t_beside_next) {
        t_beside_next = false;
        return 1;
    }
    ++t_ordered;
    return 0;
}

// Ordinary launches of `stream` so far; everything launched before the newest
// one has ended when a later launch starts.
uint64_t my_hip_ordered_launches(void* stream) {
    t_beside_stream = stream;
    return t_ordered;
}

// 0 when everything queued on `stream` has ended, 1 when not yet, otherwise a
// negative HIP error code.  Also makes sure that the queue has been submitted.
int32_t my_hip_stream_query(void* stream) {
    const hipError_t err = hipStreamQuery(static_cast<hipStream_t>(stream));
    if (err == hipSuccess) return 0;
    if (err == hipErrorNotReady) return 1;
    return -static_cast<int32_t>(err);
}

int32_t my_hip_stream_sync(void* stream) {
    hipError_t err = stream
        ? hipStreamSynchronize(static_cast<hipStream_t>(stream))
        : hipDeviceSynchronize();
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    // Also drain any sticky asynchronous error reported by the runtime.
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_event_create(void** event_out) {
    hipEvent_t e = nullptr;
    hipError_t err = hipEventCreate(&e);
    if (err == hipSuccess && event_out) {
        *event_out = static_cast<void*>(e);
    }
    return static_cast<int32_t>(err);
}

int32_t my_hip_event_destroy(void* event) {
    if (!event) {
        return static_cast<int32_t>(hipSuccess);
    }
    return static_cast<int32_t>(hipEventDestroy(static_cast<hipEvent_t>(event)));
}

int32_t my_hip_event_record(void* event, void* stream) {
    return static_cast<int32_t>(
        hipEventRecord(static_cast<hipEvent_t>(event), static_cast<hipStream_t>(stream))
    );
}

int32_t my_hip_stream_wait_event(void* stream, void* event) {
    return static_cast<int32_t>(
        hipStreamWaitEvent(static_cast<hipStream_t>(stream), static_cast<hipEvent_t>(event), 0)
    );
}

int32_t my_hip_event_elapsed_ms(float* ms_out, void* start_event, void* end_event) {
    float ms = 0.0f;
    hipError_t err = hipEventElapsedTime(
        &ms,
        static_cast<hipEvent_t>(start_event),
        static_cast<hipEvent_t>(end_event)
    );
    if (err == hipSuccess && ms_out) {
        *ms_out = ms;
    }
    return static_cast<int32_t>(err);
}

int32_t my_hip_stream_begin_capture(void* stream) {
    return static_cast<int32_t>(
        hipStreamBeginCapture(static_cast<hipStream_t>(stream), hipStreamCaptureModeThreadLocal)
    );
}

int32_t my_hip_stream_end_capture_instantiate(void* stream, void** graph_exec_out) {
    hipGraph_t graph = nullptr;
    hipError_t err = hipStreamEndCapture(static_cast<hipStream_t>(stream), &graph);
    if (err != hipSuccess) {
        return static_cast<int32_t>(err);
    }
    hipGraphExec_t exec = nullptr;
    err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    if (err == hipSuccess && graph_exec_out) {
        *graph_exec_out = static_cast<void*>(exec);
    }
    return static_cast<int32_t>(err);
}

int32_t my_hip_graph_launch(void* graph_exec, void* stream) {
    return static_cast<int32_t>(
        hipGraphLaunch(static_cast<hipGraphExec_t>(graph_exec), static_cast<hipStream_t>(stream))
    );
}

int32_t my_hip_graph_exec_destroy(void* graph_exec) {
    if (!graph_exec) {
        return static_cast<int32_t>(hipSuccess);
    }
    return static_cast<int32_t>(
        hipGraphExecDestroy(static_cast<hipGraphExec_t>(graph_exec))
    );
}

} // extern "C"
