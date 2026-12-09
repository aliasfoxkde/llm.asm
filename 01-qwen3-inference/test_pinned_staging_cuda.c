#define _POSIX_C_SOURCE 200809L

#include "../shared/pinned_staging_pool.h"
#include "../shared/readonly_file_region.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef uint64_t CUdeviceptr;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;

enum {
    CUDA_DRIVER_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19,
    CUDA_DRIVER_ATTRIBUTE_PAGEABLE_HOST_TABLES = 100,
    CUDA_DRIVER_ATTRIBUTE_READ_ONLY_HOST_REGISTER = 113,
    CUDA_MEMHOSTREGISTER_PORTABLE = 0x01,
    CUDA_MEMHOSTREGISTER_DEVICEMAP = 0x02,
    CUDA_MEMHOSTREGISTER_READ_ONLY = 0x08,
    CUDA_CONTEXT_MAP_HOST = 0x08
};

typedef struct {
    CUcontext context;
    CUresult (*mem_host_register)(void *, size_t, unsigned int);
    CUresult (*mem_host_unregister)(void *);
} cuda_host_backend;

typedef struct {
    void *library;
    CUresult (*init)(unsigned int);
    CUresult (*device_get)(CUdevice *, int);
    CUresult (*device_get_name)(char *, int, CUdevice);
    CUresult (*device_get_attribute)(int *, int, CUdevice);
    CUresult (*context_create)(CUcontext *, unsigned int, CUdevice);
    CUresult (*context_destroy)(CUcontext);
    CUresult (*mem_alloc)(CUdeviceptr *, size_t);
    CUresult (*mem_free)(CUdeviceptr);
    CUresult (*copy_h_to_d)(CUdeviceptr, const void *, size_t);
    CUresult (*copy_h_to_d_async)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*copy_d_to_h)(void *, CUdeviceptr, size_t);
    CUresult (*host_get_device_pointer)(CUdeviceptr *, CUdeviceptr,
                                        unsigned int);
    CUresult (*module_load_data)(CUmodule *, const void *);
    CUresult (*module_get_function)(CUfunction *, CUmodule, const char *);
    CUresult (*module_unload)(CUmodule);
    CUresult (*launch_kernel)(CUfunction, unsigned int, unsigned int,
                              unsigned int, unsigned int, unsigned int,
                              unsigned int, unsigned int, void *, void **,
                              void **);
    CUresult (*stream_create)(CUstream *, unsigned int);
    CUresult (*stream_destroy)(CUstream);
    CUresult (*event_create)(CUevent *, unsigned int);
    CUresult (*event_record)(CUevent, CUstream);
    CUresult (*event_synchronize)(CUevent);
    CUresult (*event_destroy)(CUevent);
    CUresult (*context_synchronize)(void);
    CUresult (*get_error_name)(CUresult, const char **);
    CUresult (*get_error_string)(CUresult, const char **);
} cuda_driver;

#define LOAD_DRIVER_SYMBOL(driver, field, symbol)                             \
    do {                                                                       \
        *(void **)(&(driver)->field) = dlsym((driver)->library, symbol);        \
        if (!(driver)->field) {                                                \
            fprintf(stderr, "missing Driver API symbol: %s\n", symbol);     \
            return 0;                                                          \
        }                                                                      \
    } while (0)

static int load_driver(cuda_driver *driver) {
    memset(driver, 0, sizeof(*driver));
    driver->library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver->library) {
        fprintf(stderr, "cannot load libcuda.so.1: %s\n", dlerror());
        return 0;
    }
    LOAD_DRIVER_SYMBOL(driver, init, "cuInit");
    LOAD_DRIVER_SYMBOL(driver, device_get, "cuDeviceGet");
    LOAD_DRIVER_SYMBOL(driver, device_get_name, "cuDeviceGetName");
    LOAD_DRIVER_SYMBOL(driver, device_get_attribute, "cuDeviceGetAttribute");
    LOAD_DRIVER_SYMBOL(driver, context_create, "cuCtxCreate_v2");
    LOAD_DRIVER_SYMBOL(driver, context_destroy, "cuCtxDestroy_v2");
    LOAD_DRIVER_SYMBOL(driver, mem_alloc, "cuMemAlloc_v2");
    LOAD_DRIVER_SYMBOL(driver, mem_free, "cuMemFree_v2");
    LOAD_DRIVER_SYMBOL(driver, copy_h_to_d, "cuMemcpyHtoD_v2");
    LOAD_DRIVER_SYMBOL(driver, copy_h_to_d_async, "cuMemcpyHtoDAsync_v2");
    LOAD_DRIVER_SYMBOL(driver, copy_d_to_h, "cuMemcpyDtoH_v2");
    LOAD_DRIVER_SYMBOL(driver, host_get_device_pointer,
                       "cuMemHostGetDevicePointer_v2");
    LOAD_DRIVER_SYMBOL(driver, module_load_data, "cuModuleLoadData");
    LOAD_DRIVER_SYMBOL(driver, module_get_function, "cuModuleGetFunction");
    LOAD_DRIVER_SYMBOL(driver, module_unload, "cuModuleUnload");
    LOAD_DRIVER_SYMBOL(driver, launch_kernel, "cuLaunchKernel");
    LOAD_DRIVER_SYMBOL(driver, stream_create, "cuStreamCreate");
    LOAD_DRIVER_SYMBOL(driver, stream_destroy, "cuStreamDestroy_v2");
    LOAD_DRIVER_SYMBOL(driver, event_create, "cuEventCreate");
    LOAD_DRIVER_SYMBOL(driver, event_record, "cuEventRecord");
    LOAD_DRIVER_SYMBOL(driver, event_synchronize, "cuEventSynchronize");
    LOAD_DRIVER_SYMBOL(driver, event_destroy, "cuEventDestroy_v2");
    LOAD_DRIVER_SYMBOL(driver, context_synchronize, "cuCtxSynchronize");
    LOAD_DRIVER_SYMBOL(driver, get_error_name, "cuGetErrorName");
    LOAD_DRIVER_SYMBOL(driver, get_error_string, "cuGetErrorString");
    return 1;
}

static int load_host_registration_symbols(void *library,
                                         cuda_host_backend *backend) {
    *(void **)(&backend->mem_host_register) =
        dlsym(library, "cuMemHostRegister_v2");
    *(void **)(&backend->mem_host_unregister) =
        dlsym(library, "cuMemHostUnregister");
    if (!backend->mem_host_register || !backend->mem_host_unregister) {
        fprintf(stderr, "missing CUDA host registration symbols\n");
        return 0;
    }
    return 1;
}

static void *host_allocate(void *context, size_t size, size_t alignment) {
    void *address = NULL;
    (void)context;
    if (posix_memalign(&address, alignment, size) != 0) return NULL;
    return address;
}

static int host_register(void *context, void *address, size_t size) {
    cuda_host_backend *backend = context;
    /* CU_MEMHOSTREGISTER_PORTABLE: visible to all CUDA contexts. */
    return backend->mem_host_register(address, size,
                                      CUDA_MEMHOSTREGISTER_PORTABLE);
}

static int host_unregister(void *context, void *address) {
    cuda_host_backend *backend = context;
    return backend->mem_host_unregister(address);
}

static void host_deallocate(void *context, void *address) {
    (void)context;
    free(address);
}

static int driver_check(cuda_driver *driver, CUresult result,
                        const char *operation) {
    if (result == 0) return 1;
    const char *name = NULL;
    const char *description = NULL;
    (void)driver->get_error_name(result, &name);
    (void)driver->get_error_string(result, &description);
    fprintf(stderr, "%s failed: %s (%d): %s\n", operation,
            name ? name : "unknown CUDA error", result,
            description ? description : "no description");
    return 0;
}

static const char benchmark_kernel_ptx[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry gather_row_xor(\n"
    " .param .u64 src,\n"
    " .param .u64 indices,\n"
    " .param .u64 output,\n"
    " .param .u32 row_count\n"
    ") {\n"
    " .reg .pred %q<4>; .reg .b32 %s<16>; .reg .b64 %t<8>;\n"
    " ld.param.u64 %t1, [src]; ld.param.u64 %t2, [indices];\n"
    " ld.param.u64 %t3, [output]; ld.param.u32 %s1, [row_count];\n"
    " mov.u32 %s2, %tid.x; mov.u32 %s3, %ctaid.x;\n"
    " mov.u32 %s4, %ntid.x; mad.lo.u32 %s2, %s3, %s4, %s2;\n"
    " shr.u32 %s5, %s2, 5; and.b32 %s6, %s2, 31;\n"
    " setp.ge.u32 %q1, %s5, %s1; @%q1 bra ROW_DONE;\n"
    " shl.b32 %s7, %s5, 2; cvt.u64.u32 %t4, %s7;\n"
    " add.u64 %t5, %t2, %t4; ld.global.u32 %s8, [%t5];\n"
    " shl.b32 %s9, %s8, 8; cvt.u64.u32 %t4, %s9;\n"
    " add.u64 %t5, %t1, %t4; mov.u32 %s10, 0; mov.u32 %s11, 0;\n"
    "LOAD_ROW: setp.ge.u32 %q2, %s10, 2; @%q2 bra REDUCE_ROW;\n"
    " shl.b32 %s12, %s10, 7; shl.b32 %s13, %s6, 2;\n"
    " add.u32 %s12, %s12, %s13; cvt.u64.u32 %t6, %s12;\n"
    " add.u64 %t7, %t5, %t6; ld.global.u32 %s14, [%t7];\n"
    " xor.b32 %s11, %s11, %s14; add.u32 %s10, %s10, 1;\n"
    " bra LOAD_ROW;\n"
    "REDUCE_ROW: shfl.sync.bfly.b32 %s15, %s11, 16, 31, -1;\n"
    " xor.b32 %s11, %s11, %s15;\n"
    " shfl.sync.bfly.b32 %s15, %s11, 8, 31, -1;\n"
    " xor.b32 %s11, %s11, %s15;\n"
    " shfl.sync.bfly.b32 %s15, %s11, 4, 31, -1;\n"
    " xor.b32 %s11, %s11, %s15;\n"
    " shfl.sync.bfly.b32 %s15, %s11, 2, 31, -1;\n"
    " xor.b32 %s11, %s11, %s15;\n"
    " shfl.sync.bfly.b32 %s15, %s11, 1, 31, -1;\n"
    " xor.b32 %s11, %s11, %s15; setp.ne.u32 %q3, %s6, 0;\n"
    " @%q3 bra ROW_DONE; shl.b32 %s7, %s5, 2;\n"
    " cvt.u64.u32 %t4, %s7; add.u64 %t5, %t3, %t4;\n"
    " st.global.u32 [%t5], %s11;\n"
    "ROW_DONE: ret; }\n";

static int write_full(int descriptor, const uint8_t *bytes, size_t size) {
    size_t written = 0;
    while (written < size) {
        ssize_t count = write(descriptor, bytes + written, size - written);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return 0;
        written += (size_t)count;
    }
    return 1;
}

static int run_mapped_file_read(cuda_driver *driver,
                               cuda_host_backend *host_backend,
                               CUdevice device) {
    static const char module_ptx[] =
        ".version 6.0\n"
        ".target sm_70\n"
        ".address_size 64\n"
        ".visible .entry copy_host_bytes(\n"
        " .param .u64 src,\n"
        " .param .u64 dst,\n"
        " .param .u32 count\n"
        ") {\n"
        " .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<5>;\n"
        " ld.param.u64 %rd1, [src]; ld.param.u64 %rd2, [dst];\n"
        " ld.param.u32 %r1, [count];\n"
        " mov.u32 %r2, %tid.x; mov.u32 %r4, %ctaid.x;\n"
        " mov.u32 %r5, %ntid.x; mad.lo.u32 %r2, %r4, %r5, %r2;\n"
        " setp.ge.u32 %p1, %r2, %r1; @%p1 bra DONE;\n"
        " cvt.u64.u32 %rd3, %r2; add.u64 %rd4, %rd1, %rd3;\n"
        " ld.global.u8 %r3, [%rd4]; add.u64 %rd4, %rd2, %rd3;\n"
        " st.global.u8 [%rd4], %r3;\n"
        "DONE: ret; }\n";
    enum { PAGE_BYTES = 4096, THREADS = 256 };
    char file_path[] = "/tmp/llm-asm-host-map-XXXXXX";
    readonly_file_region file_region = {0};
    CUdeviceptr device_alias = 0;
    CUdeviceptr device_output = 0;
    CUmodule module = NULL;
    CUfunction function = NULL;
    uint8_t expected[PAGE_BYTES];
    uint8_t actual[PAGE_BYTES];
    uint64_t device_id = 1;
    unsigned int count = PAGE_BYTES;
    CUdeviceptr source_argument;
    CUdeviceptr destination_argument;
    void *kernel_parameters[3];
    int can_map_host = 0;
    int pageable_host_tables = 0;
    int read_only_register = 0;
    unsigned int register_flags = CUDA_MEMHOSTREGISTER_DEVICEMAP;
    int descriptor = -1;
    int mapped = 0;
    int acquired = 0;
    int registered = 0;
    int pin_state_set = 0;
    int result = 1;
    int kernel_launched = 0;
    int kernel_complete = 0;
    int host_unregistered = 0;
    size_t index;

    if (sysconf(_SC_PAGESIZE) != PAGE_BYTES) {
        fprintf(stderr, "test requires 4096-byte host pages\n");
        return 1;
    }
    if (!driver_check(driver, driver->device_get_attribute(&can_map_host,
                                                  CUDA_DRIVER_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
                                                  device),
                      "cuDeviceGetAttribute(CAN_MAP_HOST_MEMORY)"))
        return 1;
    if (!driver_check(driver, driver->device_get_attribute(
                          &pageable_host_tables,
                          CUDA_DRIVER_ATTRIBUTE_PAGEABLE_HOST_TABLES, device),
                      "cuDeviceGetAttribute(PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES)") ||
        !driver_check(driver, driver->device_get_attribute(
                          &read_only_register,
                          CUDA_DRIVER_ATTRIBUTE_READ_ONLY_HOST_REGISTER,
                          device),
                      "cuDeviceGetAttribute(READ_ONLY_HOST_REGISTER_SUPPORTED)"))
        return 1;
    if (!can_map_host) {
        fprintf(stderr, "visible device cannot map registered host memory\n");
        return 1;
    }
    if (!pageable_host_tables) {
        if (!read_only_register) {
            fprintf(stderr, "device cannot register read-only mmap pages\n");
            return 1;
        }
        register_flags |= CUDA_MEMHOSTREGISTER_READ_ONLY;
    }
    printf("host_page_table_access=%d read_only_registration=%d flags=0x%x\n",
           pageable_host_tables, read_only_register, register_flags);
    for (index = 0; index < sizeof(expected); ++index)
        expected[index] = (uint8_t)(index * 29u + 7u);
    descriptor = mkstemp(file_path);
    if (descriptor < 0 || !write_full(descriptor, expected, sizeof(expected))) {
        fprintf(stderr, "could not create deterministic mapped-host file\n");
        goto cleanup;
    }
    if (close(descriptor) != 0) {
        descriptor = -1;
        fprintf(stderr, "could not close deterministic mapped-host file\n");
        goto cleanup;
    }
    descriptor = -1;
    if (readonly_file_region_open(&file_region, file_path, 1, 1) !=
            READONLY_FILE_REGION_OK ||
        file_region.size != sizeof(expected) ||
        memcmp(file_region.data, expected, sizeof(expected)) != 0) {
        fprintf(stderr, "read-only file mapping did not preserve test bytes\n");
        goto cleanup;
    }
    if (!driver_check(driver, host_backend->mem_host_register(
                         (void *)file_region.data, file_region.size,
                         register_flags),
                      "cuMemHostRegister(MAPPED)"))
        goto cleanup;
    registered = 1;
    if (memory_region_set_pin_state(&file_region.region,
                                    MEMORY_REGION_PINNED) != MEMORY_REGION_OK) {
        fprintf(stderr, "could not record host mapping pin state\n");
        goto cleanup;
    }
    pin_state_set = 1;
    if (!driver_check(driver, driver->host_get_device_pointer(
                          &device_alias, (CUdeviceptr)file_region.data, 0),
                      "cuMemHostGetDevicePointer") ||
        !driver_check(driver, driver->mem_alloc(&device_output, PAGE_BYTES),
                      "cuMemAlloc(mapped test output)"))
        goto cleanup;
    if (memory_region_map(&file_region.region, device_id,
                          (uintptr_t)device_alias, file_region.size) !=
        MEMORY_REGION_OK) {
        fprintf(stderr, "memory-region host mapping registration failed\n");
        goto cleanup;
    }
    mapped = 1;
    if (memory_region_acquire(&file_region.region) != MEMORY_REGION_OK) {
        fprintf(stderr, "could not acquire mapped file region for kernel use\n");
        goto cleanup;
    }
    acquired = 1;
    if (!driver_check(driver, driver->module_load_data(&module, module_ptx),
                      "cuModuleLoadData(host mapping kernel)") ||
        !driver_check(driver, driver->module_get_function(&function, module,
                                                 "copy_host_bytes"),
                      "cuModuleGetFunction(host mapping kernel)"))
        goto cleanup;
    source_argument = device_alias;
    destination_argument = device_output;
    kernel_parameters[0] = &source_argument;
    kernel_parameters[1] = &destination_argument;
    kernel_parameters[2] = &count;
    if (!driver_check(driver, driver->launch_kernel(
                          function, PAGE_BYTES / THREADS, 1, 1, THREADS, 1, 1,
                          0, NULL, kernel_parameters, NULL),
                      "cuLaunchKernel(mapped host read)"))
        goto cleanup;
    kernel_launched = 1;
    if (!driver_check(driver, driver->context_synchronize(), "cuCtxSynchronize"))
        goto cleanup;
    kernel_complete = 1;
    if (!driver_check(driver, driver->copy_d_to_h(actual, device_output,
                                          sizeof(actual)),
                      "cuMemcpyDtoH(mapped host result)"))
        goto cleanup;
    if (memcmp(expected, actual, sizeof(expected)) != 0) {
        fprintf(stderr, "mapped-host CPU/GPU byte parity failed\n");
        goto cleanup;
    }
    printf("mapped_file_bytes=%zu cpu_gpu_bytes=%d host_mapping=PASS\n",
           file_region.size, PAGE_BYTES);
    result = 0;

cleanup:
    if (kernel_launched && !kernel_complete &&
        driver->context_synchronize() != 0) {
        fprintf(stderr, "kernel may still reference host mapping; defer cleanup to context teardown\n");
        result = 1;
    } else if (kernel_launched) {
        kernel_complete = 1;
    }
    if (acquired && memory_region_release(&file_region.region) !=
                        MEMORY_REGION_OK)
        result = 1;
    if (module && (!kernel_launched || kernel_complete) &&
        !driver_check(driver, driver->module_unload(module), "cuModuleUnload"))
        result = 1;
    if (registered && (!kernel_launched || kernel_complete) &&
        driver_check(driver, host_backend->mem_host_unregister(
                         (void *)file_region.data),
                     "cuMemHostUnregister(mapped file)"))
        host_unregistered = 1;
    else if (registered)
        result = 1;
    if (mapped && host_unregistered &&
        memory_region_unmap(&file_region.region, device_id) !=
                      MEMORY_REGION_OK)
        result = 1;
    if (pin_state_set && host_unregistered &&
        memory_region_set_pin_state(&file_region.region,
                                    MEMORY_REGION_UNPINNED) != MEMORY_REGION_OK)
        result = 1;
    if (device_output && (!kernel_launched || kernel_complete) &&
        !driver_check(driver, driver->mem_free(device_output),
                      "cuMemFree(mapped test output)"))
        result = 1;
    if (file_region.region.state != MEMORY_REGION_UNINITIALIZED &&
        (!registered || host_unregistered) &&
        readonly_file_region_close(&file_region) != READONLY_FILE_REGION_OK)
        result = 1;
    if (descriptor >= 0) (void)close(descriptor);
    (void)unlink(file_path);
    if (result == 0)
        puts("Read-only host-file mapping on V100: PASS");
    return result;
}

static int launch_row_xor(cuda_driver *driver, CUfunction function,
                          CUdeviceptr source, CUdeviceptr indices,
                          CUdeviceptr output, unsigned int row_count,
                          CUstream stream) {
    CUdeviceptr source_argument = source;
    CUdeviceptr indices_argument = indices;
    CUdeviceptr output_argument = output;
    unsigned int count_argument = row_count;
    void *parameters[4] = {&source_argument, &indices_argument,
                           &output_argument, &count_argument};
    enum { THREADS = 128, WARPS_PER_BLOCK = THREADS / 32 };

    return driver_check(driver,
                        driver->launch_kernel(
                            function, row_count / WARPS_PER_BLOCK, 1, 1,
                            THREADS, 1, 1, 0, stream, parameters, NULL),
                        "cuLaunchKernel(gather_row_xor)");
}

static uint32_t row_xor_checksum(const uint8_t *row) {
    uint32_t checksum = 0;
    unsigned int word_index;
    for (word_index = 0; word_index < 64; ++word_index) {
        uint32_t word;
        memcpy(&word, row + word_index * sizeof(word), sizeof(word));
        checksum ^= word;
    }
    return checksum;
}

static uint64_t elapsed_nanoseconds(const struct timespec *start,
                                    const struct timespec *end) {
    uint64_t start_ns = (uint64_t)start->tv_sec * UINT64_C(1000000000) +
                        (uint64_t)start->tv_nsec;
    uint64_t end_ns = (uint64_t)end->tv_sec * UINT64_C(1000000000) +
                      (uint64_t)end->tv_nsec;
    return end_ns - start_ns;
}

static void sort_samples(uint64_t *samples, size_t sample_count) {
    size_t i;
    for (i = 0; i < sample_count; ++i) {
        size_t j;
        for (j = i + 1; j < sample_count; ++j) {
            if (samples[j] < samples[i]) {
                uint64_t temporary = samples[i];
                samples[i] = samples[j];
                samples[j] = temporary;
            }
        }
    }
}

static int run_mapped_read_benchmark(cuda_driver *driver,
                                    cuda_host_backend *host_backend,
                                    CUdevice device) {
    enum {
        TABLE_BYTES = 8 * 1024 * 1024,
        ROW_BYTES = 256,
        TABLE_ROWS = TABLE_BYTES / ROW_BYTES,
        QUERY_COUNT = 8192,
        QUERY_BYTES = QUERY_COUNT * (int)sizeof(uint32_t),
        GATHER_BYTES = QUERY_COUNT * ROW_BYTES,
        DIRECT_SAMPLES = 5,
        STAGED_SAMPLES = 3,
        PAGE_BYTES = 4096
    };
    static const char *workload_names[] = {"hot_64k", "sequential_2m",
                                           "random_8m"};
    const int attribute_can_map_host =
        CUDA_DRIVER_ATTRIBUTE_CAN_MAP_HOST_MEMORY;
    const int attribute_pageable_host_tables =
        CUDA_DRIVER_ATTRIBUTE_PAGEABLE_HOST_TABLES;
    const int attribute_read_only_register =
        CUDA_DRIVER_ATTRIBUTE_READ_ONLY_HOST_REGISTER;
    char path[] = "/tmp/llm-asm-map-bench-XXXXXX";
    readonly_file_region source_region = {0};
    pinned_staging_backend pool_backend;
    pinned_staging_pool staging_pool = {0};
    pinned_staging_lease staging_lease = {0};
    CUdeviceptr device_indices = 0;
    CUdeviceptr device_output = 0;
    CUdeviceptr device_staged_rows = 0;
    CUdeviceptr device_alias = 0;
    CUmodule module = NULL;
    CUfunction gather_function = NULL;
    uint8_t *table_bytes = NULL;
    uint32_t *indices = NULL;
    uint32_t *expected = NULL;
    uint32_t *actual = NULL;
    uint32_t *linear_indices = NULL;
    uint64_t direct_times[DIRECT_SAMPLES];
    uint64_t staged_times[STAGED_SAMPLES];
    uint64_t device_id = 1;
    unsigned int registration_flags = CUDA_MEMHOSTREGISTER_DEVICEMAP;
    int can_map_host = 0;
    int pageable_host_tables = 0;
    int read_only_register = 0;
    int descriptor = -1;
    int source_registered = 0;
    int source_mapped = 0;
    int source_acquired = 0;
    int source_pin_state_set = 0;
    int kernel_active = 0;
    int kernel_complete = 0;
    int result = 1;
    size_t byte_index;
    size_t workload;

    if (sysconf(_SC_PAGESIZE) != PAGE_BYTES) {
        fprintf(stderr, "benchmark requires 4096-byte host pages\n");
        return 1;
    }
    if (!driver_check(driver,
                      driver->device_get_attribute(&can_map_host,
                                                   attribute_can_map_host,
                                                   device),
                      "cuDeviceGetAttribute(CAN_MAP_HOST_MEMORY)") ||
        !driver_check(driver,
                      driver->device_get_attribute(
                          &pageable_host_tables, attribute_pageable_host_tables,
                          device),
                      "cuDeviceGetAttribute(PAGEABLE_HOST_TABLES)") ||
        !driver_check(driver,
                      driver->device_get_attribute(
                          &read_only_register, attribute_read_only_register,
                          device),
                      "cuDeviceGetAttribute(READ_ONLY_HOST_REGISTER)"))
        return 1;
    if (!can_map_host) {
        fprintf(stderr, "visible device does not support host mapping\n");
        return 1;
    }
    if (!pageable_host_tables) {
        if (!read_only_register) {
            fprintf(stderr, "device cannot map read-only host pages\n");
            return 1;
        }
        registration_flags |= CUDA_MEMHOSTREGISTER_READ_ONLY;
    }
    table_bytes = malloc(TABLE_BYTES);
    indices = malloc(QUERY_BYTES);
    expected = malloc(QUERY_BYTES);
    actual = malloc(QUERY_BYTES);
    linear_indices = malloc(QUERY_BYTES);
    if (!table_bytes || !indices || !expected || !actual || !linear_indices) {
        fprintf(stderr, "benchmark host allocation failed\n");
        goto cleanup;
    }
    for (byte_index = 0; byte_index < TABLE_BYTES; ++byte_index)
        table_bytes[byte_index] =
            (uint8_t)((byte_index * 13u + (byte_index >> 5) * 17u) & 0xffu);
    descriptor = mkstemp(path);
    if (descriptor < 0 || !write_full(descriptor, table_bytes, TABLE_BYTES)) {
        fprintf(stderr, "could not create benchmark host table\n");
        goto cleanup;
    }
    if (close(descriptor) != 0) {
        descriptor = -1;
        fprintf(stderr, "could not close benchmark host table\n");
        goto cleanup;
    }
    descriptor = -1;
    if (readonly_file_region_open(&source_region, path, 2, 1) !=
            READONLY_FILE_REGION_OK ||
        source_region.size != TABLE_BYTES) {
        fprintf(stderr, "could not map benchmark host table read-only\n");
        goto cleanup;
    }
    if (!driver_check(driver,
                      host_backend->mem_host_register(
                          (void *)source_region.data, source_region.size,
                          registration_flags),
                      "cuMemHostRegister(benchmark table)"))
        goto cleanup;
    source_registered = 1;
    if (memory_region_set_pin_state(&source_region.region,
                                    MEMORY_REGION_PINNED) != MEMORY_REGION_OK) {
        fprintf(stderr, "could not record benchmark table pin state\n");
        goto cleanup;
    }
    source_pin_state_set = 1;
    if (!driver_check(driver,
                      driver->host_get_device_pointer(
                          &device_alias, (CUdeviceptr)source_region.data, 0),
                      "cuMemHostGetDevicePointer(benchmark table)"))
        goto cleanup;
    if (memory_region_map(&source_region.region, device_id,
                          (uintptr_t)device_alias, source_region.size) !=
        MEMORY_REGION_OK) {
        fprintf(stderr, "could not acquire benchmark device mapping\n");
        goto cleanup;
    }
    source_mapped = 1;
    if (memory_region_acquire(&source_region.region) != MEMORY_REGION_OK) {
        fprintf(stderr, "could not acquire benchmark mapping reference\n");
        goto cleanup;
    }
    source_acquired = 1;
    pool_backend.context = host_backend;
    pool_backend.allocate = host_allocate;
    pool_backend.register_host = host_register;
    pool_backend.unregister_host = host_unregister;
    pool_backend.deallocate = host_deallocate;
    if (pinned_staging_pool_init(&staging_pool, &pool_backend, GATHER_BYTES,
                                 1, PAGE_BYTES) != PINNED_STAGING_OK ||
        pinned_staging_acquire(&staging_pool, GATHER_BYTES,
                               &staging_lease) != PINNED_STAGING_OK) {
        fprintf(stderr, "could not allocate bounded gather staging buffer\n");
        goto cleanup;
    }
    if (!driver_check(driver, driver->mem_alloc(&device_indices, QUERY_BYTES),
                      "cuMemAlloc(benchmark indices)") ||
        !driver_check(driver, driver->mem_alloc(&device_output, QUERY_BYTES),
                      "cuMemAlloc(benchmark output)") ||
        !driver_check(driver,
                      driver->mem_alloc(&device_staged_rows, GATHER_BYTES),
                      "cuMemAlloc(staged rows)"))
        goto cleanup;

    /* The same sm_70 PTX kernel is used for direct and staged rows. */
    if (!driver_check(driver,
                      driver->module_load_data(&module, benchmark_kernel_ptx),
                      "cuModuleLoadData(benchmark kernel)"))
        goto cleanup;
    if (!driver_check(driver,
                      driver->module_get_function(&gather_function, module,
                                                  "gather_row_xor"),
                      "cuModuleGetFunction(gather_row_xor)"))
        goto cleanup;

    for (workload = 0; workload < 3; ++workload) {
        uint32_t random_state = UINT32_C(0x6d2b79f5);
        size_t query;
        for (query = 0; query < QUERY_COUNT; ++query) {
            uint32_t row;
            if (workload == 0) {
                random_state ^= random_state << 13;
                random_state ^= random_state >> 17;
                random_state ^= random_state << 5;
                row = random_state & 255u;
            } else if (workload == 1) {
                row = (uint32_t)(query % TABLE_ROWS);
            } else {
                random_state ^= random_state << 13;
                random_state ^= random_state >> 17;
                random_state ^= random_state << 5;
                row = random_state & (TABLE_ROWS - 1u);
            }
            indices[query] = row;
            expected[query] = row_xor_checksum(source_region.data +
                                               (size_t)row * ROW_BYTES);
            linear_indices[query] = (uint32_t)query;
        }
        kernel_active = 1;
        kernel_complete = 0;
        if (!driver_check(driver,
                          driver->copy_h_to_d(device_indices, indices,
                                              QUERY_BYTES),
                          "cuMemcpyHtoD(benchmark indices)") ||
            !launch_row_xor(driver, gather_function, device_alias,
                            device_indices, device_output, QUERY_COUNT,
                            NULL) ||
            !driver_check(driver, driver->context_synchronize(),
                          "cuCtxSynchronize(benchmark warmup)"))
            goto cleanup;
        kernel_active = 0;
        kernel_complete = 1;
        for (query = 0; query < DIRECT_SAMPLES; ++query) {
            struct timespec start;
            struct timespec end;
            if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) goto cleanup;
            kernel_active = 1;
            kernel_complete = 0;
            if (!launch_row_xor(driver, gather_function, device_alias,
                                device_indices, device_output, QUERY_COUNT,
                                NULL) ||
                !driver_check(driver, driver->context_synchronize(),
                              "cuCtxSynchronize(direct benchmark)"))
                goto cleanup;
            kernel_active = 0;
            kernel_complete = 1;
            if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) goto cleanup;
            direct_times[query] = elapsed_nanoseconds(&start, &end);
        }
        if (!driver_check(driver,
                          driver->copy_d_to_h(actual, device_output,
                                              QUERY_BYTES),
                          "cuMemcpyDtoH(direct benchmark output)"))
            goto cleanup;
        if (memcmp(expected, actual, QUERY_BYTES) != 0) {
            fprintf(stderr, "direct mapped-read checksum parity failed\n");
            goto cleanup;
        }
        sort_samples(direct_times, DIRECT_SAMPLES);
        if (!driver_check(driver,
                          driver->copy_h_to_d(device_indices, linear_indices,
                                              QUERY_BYTES),
                          "cuMemcpyHtoD(staged row indices)"))
            goto cleanup;
        for (query = 0; query < QUERY_COUNT; ++query)
            memcpy((uint8_t *)staging_lease.address + query * ROW_BYTES,
                   source_region.data +
                       (size_t)indices[query] * ROW_BYTES,
                   ROW_BYTES);
        if (!driver_check(driver,
                          driver->copy_h_to_d(device_staged_rows,
                                              staging_lease.address,
                                              GATHER_BYTES),
                          "cuMemcpyHtoD(staged warmup rows)"))
            goto cleanup;
        kernel_active = 1;
        kernel_complete = 0;
        if (!launch_row_xor(driver, gather_function, device_staged_rows,
                            device_indices, device_output, QUERY_COUNT,
                            NULL) ||
            !driver_check(driver, driver->context_synchronize(),
                          "cuCtxSynchronize(staged warmup)"))
            goto cleanup;
        kernel_active = 0;
        kernel_complete = 1;
        for (query = 0; query < STAGED_SAMPLES; ++query) {
            struct timespec start;
            struct timespec end;
            size_t row_index;
            if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) goto cleanup;
            for (row_index = 0; row_index < QUERY_COUNT; ++row_index)
                memcpy((uint8_t *)staging_lease.address +
                           row_index * ROW_BYTES,
                       source_region.data +
                           (size_t)indices[row_index] * ROW_BYTES,
                       ROW_BYTES);
            if (!driver_check(driver,
                              driver->copy_h_to_d(device_staged_rows,
                                                  staging_lease.address,
                                                  GATHER_BYTES),
                              "cuMemcpyHtoD(gathered rows)"))
                goto cleanup;
            kernel_active = 1;
            kernel_complete = 0;
            if (!launch_row_xor(driver, gather_function, device_staged_rows,
                                device_indices, device_output, QUERY_COUNT,
                                NULL) ||
                !driver_check(driver, driver->context_synchronize(),
                              "cuCtxSynchronize(staged benchmark)"))
                goto cleanup;
            kernel_active = 0;
            kernel_complete = 1;
            if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) goto cleanup;
            staged_times[query] = elapsed_nanoseconds(&start, &end);
        }
        if (!driver_check(driver,
                          driver->copy_d_to_h(actual, device_output,
                                              QUERY_BYTES),
                          "cuMemcpyDtoH(staged benchmark output)"))
            goto cleanup;
        if (memcmp(expected, actual, QUERY_BYTES) != 0) {
            fprintf(stderr, "gather plus H2D checksum parity failed\n");
            goto cleanup;
        }
        sort_samples(staged_times, STAGED_SAMPLES);
        printf("workload=%s table_bytes=%d rows=%d direct_median_us=%.3f direct_ns_per_row=%.2f direct_logical_GB_s=%.3f staged_gather_h2d_median_us=%.3f staged_ns_per_row=%.2f staging_bytes=%d parity=PASS\n",
               workload_names[workload], TABLE_BYTES, QUERY_COUNT,
               (double)direct_times[DIRECT_SAMPLES / 2] / 1000.0,
               (double)direct_times[DIRECT_SAMPLES / 2] / QUERY_COUNT,
                   (double)GATHER_BYTES /
                   (double)direct_times[DIRECT_SAMPLES / 2],
               (double)staged_times[STAGED_SAMPLES / 2] / 1000.0,
               (double)staged_times[STAGED_SAMPLES / 2] / QUERY_COUNT,
               GATHER_BYTES);
        printf("samples workload=%s direct_us=", workload_names[workload]);
        for (query = 0; query < DIRECT_SAMPLES; ++query)
            printf("%s%.3f", query ? "," : "",
                   (double)direct_times[query] / 1000.0);
        printf(" staged_gather_h2d_us=");
        for (query = 0; query < STAGED_SAMPLES; ++query)
            printf("%s%.3f", query ? "," : "",
                   (double)staged_times[query] / 1000.0);
        putchar('\n');
    }
    result = 0;
    printf("mapped_table_bytes=%d query_rows=%d pinned_staging_peak_bytes=%zu\n",
           TABLE_BYTES, QUERY_COUNT, staging_pool.peak_pinned_bytes);

cleanup:
    if (kernel_active && driver->context_synchronize() == 0) {
        kernel_active = 0;
        kernel_complete = 1;
    }
    if (source_acquired && !kernel_active &&
        memory_region_release(&source_region.region) != MEMORY_REGION_OK)
        result = 1;
    if (module && (!kernel_active || kernel_complete) &&
        !driver_check(driver, driver->module_unload(module),
                      "cuModuleUnload(benchmark)"))
        result = 1;
    if (staging_lease.address &&
        pinned_staging_release(&staging_pool, &staging_lease) !=
            PINNED_STAGING_OK)
        result = 1;
    if (staging_pool.slots &&
        pinned_staging_pool_destroy(&staging_pool) != PINNED_STAGING_OK)
        result = 1;
    if (source_registered && !kernel_active &&
        driver_check(driver,
                     host_backend->mem_host_unregister(
                         (void *)source_region.data),
                     "cuMemHostUnregister(benchmark table)")) {
        if (source_mapped &&
            memory_region_unmap(&source_region.region, device_id) !=
                MEMORY_REGION_OK)
            result = 1;
        if (source_pin_state_set &&
            memory_region_set_pin_state(&source_region.region,
                                        MEMORY_REGION_UNPINNED) !=
                MEMORY_REGION_OK)
            result = 1;
        source_registered = 0;
    } else if (source_registered) {
        result = 1;
    }
    if (device_staged_rows && !kernel_active &&
        !driver_check(driver, driver->mem_free(device_staged_rows),
                      "cuMemFree(staged rows)"))
        result = 1;
    if (device_output && !kernel_active &&
        !driver_check(driver, driver->mem_free(device_output),
                      "cuMemFree(benchmark output)"))
        result = 1;
    if (device_indices && !kernel_active &&
        !driver_check(driver, driver->mem_free(device_indices),
                      "cuMemFree(benchmark indices)"))
        result = 1;
    if (source_region.region.state != MEMORY_REGION_UNINITIALIZED &&
        !source_registered && !kernel_active &&
        readonly_file_region_close(&source_region) != READONLY_FILE_REGION_OK)
        result = 1;
    if (descriptor >= 0) (void)close(descriptor);
    (void)unlink(path);
    free(linear_indices);
    free(actual);
    free(expected);
    free(indices);
    free(table_bytes);
    if (result == 0) puts("Mapped-host versus gather+H2D benchmark: PASS");
    return result;
}

static int run_async_staging_pipeline(cuda_driver *driver,
                                     cuda_host_backend *host_backend) {
    enum {
        TABLE_BYTES = 8 * 1024 * 1024,
        ROW_BYTES = 256,
        TABLE_ROWS = TABLE_BYTES / ROW_BYTES,
        ROWS_PER_BATCH = 4096,
        BATCH_BYTES = ROWS_PER_BATCH * ROW_BYTES,
        BATCH_COUNT = 4,
        QUEUE_DEPTH = 2,
        INDEX_BYTES = ROWS_PER_BATCH * (int)sizeof(uint32_t),
        PAGE_BYTES = 4096,
        STREAM_NON_BLOCKING = 1
    };
    uint8_t *table = NULL;
    uint32_t *indices = NULL;
    uint32_t *expected = NULL;
    uint32_t *actual = NULL;
    uint8_t *actual_rows = NULL;
    pinned_staging_backend pool_backend = {
        host_backend, host_allocate, host_register, host_unregister,
        host_deallocate};
    pinned_staging_pool pool = {0};
    pinned_staging_lease leases[QUEUE_DEPTH] = {{0}};
    CUstream streams[QUEUE_DEPTH] = {NULL};
    CUevent completions[QUEUE_DEPTH] = {NULL};
    CUdeviceptr device_indices = 0;
    CUdeviceptr device_rows[QUEUE_DEPTH] = {0};
    CUdeviceptr device_outputs[QUEUE_DEPTH] = {0};
    int pending_batch[QUEUE_DEPTH] = {-1, -1};
    CUmodule module = NULL;
    CUfunction kernel = NULL;
    int context_synchronized = 0;
    int result = 1;
    size_t i;
    unsigned int batch;

    table = malloc(TABLE_BYTES);
    indices = malloc(INDEX_BYTES);
    expected = malloc((size_t)BATCH_COUNT * INDEX_BYTES);
    actual = malloc(INDEX_BYTES);
    actual_rows = malloc(BATCH_BYTES);
    if (!table || !indices || !expected || !actual || !actual_rows) {
        fprintf(stderr, "async pipeline host allocation failed\n");
        goto cleanup;
    }
    for (i = 0; i < TABLE_BYTES; ++i)
        table[i] = (uint8_t)((i * 29u + (i >> 7) * 11u) & 0xffu);
    for (i = 0; i < ROWS_PER_BATCH; ++i) indices[i] = (uint32_t)i;

    if (pinned_staging_pool_init(&pool, &pool_backend,
                                 (size_t)QUEUE_DEPTH * BATCH_BYTES,
                                 QUEUE_DEPTH, PAGE_BYTES) != PINNED_STAGING_OK ||
        !driver_check(driver, driver->mem_alloc(&device_indices, INDEX_BYTES),
                      "cuMemAlloc(async indices)") ||
        !driver_check(driver, driver->copy_h_to_d(device_indices, indices,
                                                  INDEX_BYTES),
                      "cuMemcpyHtoD(async indices)"))
        goto cleanup;
    if (!driver_check(driver,
                      driver->module_load_data(&module, benchmark_kernel_ptx),
                      "cuModuleLoadData(async staging)") ||
        !driver_check(driver,
                      driver->module_get_function(&kernel, module,
                                                  "gather_row_xor"),
                      "cuModuleGetFunction(async staging)"))
        goto cleanup;
    for (i = 0; i < QUEUE_DEPTH; ++i) {
        if (!driver_check(driver,
                          driver->stream_create(&streams[i],
                                               STREAM_NON_BLOCKING),
                          "cuStreamCreate(async staging)") ||
            !driver_check(driver, driver->event_create(&completions[i], 0),
                          "cuEventCreate(async staging)") ||
            !driver_check(driver,
                          driver->mem_alloc(&device_rows[i], BATCH_BYTES),
                          "cuMemAlloc(async rows)") ||
            !driver_check(driver,
                          driver->mem_alloc(&device_outputs[i], INDEX_BYTES),
                          "cuMemAlloc(async outputs)"))
            goto cleanup;
    }

    for (batch = 0; batch < BATCH_COUNT; ++batch) {
        unsigned int slot = batch % QUEUE_DEPTH;
        size_t row;
        uint32_t *batch_expected = expected + (size_t)batch * ROWS_PER_BATCH;

        if (pending_batch[slot] >= 0) {
            unsigned int completed = (unsigned int)pending_batch[slot];
            if (!driver_check(driver,
                              driver->event_synchronize(completions[slot]),
                              "cuEventSynchronize(async batch reuse)") ||
                !driver_check(driver,
                              driver->copy_d_to_h(actual, device_outputs[slot],
                                                  INDEX_BYTES),
                              "cuMemcpyDtoH(async batch output)") ||
                !driver_check(driver,
                              driver->copy_d_to_h(actual_rows,
                                                  device_rows[slot],
                                                  BATCH_BYTES),
                              "cuMemcpyDtoH(async batch rows)"))
                goto cleanup;
            if (memcmp(actual_rows, leases[slot].address, BATCH_BYTES) != 0) {
                fprintf(stderr, "async batch %u row-byte parity failed\n",
                        completed);
                goto cleanup;
            }
            if (memcmp(actual, expected + (size_t)completed * ROWS_PER_BATCH,
                       INDEX_BYTES) != 0) {
                fprintf(stderr, "async batch %u checksum parity failed\n",
                        completed);
                goto cleanup;
            }
            if (pinned_staging_release(&pool, &leases[slot]) !=
                PINNED_STAGING_OK) {
                fprintf(stderr, "async batch lease release failed\n");
                goto cleanup;
            }
            pending_batch[slot] = -1;
        }
        if (pinned_staging_acquire(&pool, BATCH_BYTES, &leases[slot]) !=
                PINNED_STAGING_OK ||
            leases[slot].slot_index != slot) {
            fprintf(stderr, "async queue could not acquire expected slot\n");
            goto cleanup;
        }
        for (row = 0; row < ROWS_PER_BATCH; ++row) {
            uint32_t table_row =
                (batch * 101u + (uint32_t)row * 37u +
                 (uint32_t)(row >> 4) * 13u) & (TABLE_ROWS - 1u);
            const uint8_t *source = table + (size_t)table_row * ROW_BYTES;
            memcpy((uint8_t *)leases[slot].address + row * ROW_BYTES, source,
                   ROW_BYTES);
            batch_expected[row] = row_xor_checksum(source);
        }
        if (!driver_check(driver,
                          driver->copy_h_to_d_async(
                              device_rows[slot], leases[slot].address,
                              BATCH_BYTES, streams[slot]),
                          "cuMemcpyHtoDAsync(staged batch)"))
            goto cleanup;
        context_synchronized = 0;
        if (!launch_row_xor(driver, kernel, device_rows[slot], device_indices,
                            device_outputs[slot], ROWS_PER_BATCH,
                            streams[slot]) ||
            !driver_check(driver,
                          driver->event_record(completions[slot],
                                               streams[slot]),
                          "cuEventRecord(async batch completion)"))
            goto cleanup;
        pending_batch[slot] = (int)batch;
    }

    for (i = 0; i < QUEUE_DEPTH; ++i) {
        if (pending_batch[i] < 0) continue;
        batch = (unsigned int)pending_batch[i];
        if (!driver_check(driver, driver->event_synchronize(completions[i]),
                          "cuEventSynchronize(async batch drain)") ||
            !driver_check(driver,
                          driver->copy_d_to_h(actual, device_outputs[i],
                                              INDEX_BYTES),
                          "cuMemcpyDtoH(async batch drain output)") ||
            !driver_check(driver,
                          driver->copy_d_to_h(actual_rows, device_rows[i],
                                              BATCH_BYTES),
                          "cuMemcpyDtoH(async batch drain rows)"))
            goto cleanup;
        if (memcmp(actual_rows, leases[i].address, BATCH_BYTES) != 0) {
            fprintf(stderr, "async batch %u row-byte parity failed\n", batch);
            goto cleanup;
        }
        if (memcmp(actual, expected + (size_t)batch * ROWS_PER_BATCH,
                   INDEX_BYTES) != 0) {
            fprintf(stderr, "async batch %u checksum parity failed\n", batch);
            goto cleanup;
        }
        if (pinned_staging_release(&pool, &leases[i]) != PINNED_STAGING_OK) {
            fprintf(stderr, "async batch lease release failed\n");
            goto cleanup;
        }
        pending_batch[i] = -1;
    }
    context_synchronized = 1;
    printf("async_batches=%d queue_depth=%d rows_per_batch=%d h2d_bytes=%d "
           "peak_pinned_bytes=%zu completion_events=%d parity=PASS\n",
           BATCH_COUNT, QUEUE_DEPTH, ROWS_PER_BATCH,
           BATCH_COUNT * BATCH_BYTES, pool.peak_pinned_bytes, BATCH_COUNT);
    result = 0;

cleanup:
    if (!context_synchronized &&
        driver_check(driver, driver->context_synchronize(),
                     "cuCtxSynchronize(async pipeline cleanup)"))
        context_synchronized = 1;
    if (context_synchronized) {
        for (i = 0; i < QUEUE_DEPTH; ++i) {
            if (leases[i].address &&
                pinned_staging_release(&pool, &leases[i]) != PINNED_STAGING_OK)
                result = 1;
            if (completions[i] &&
                !driver_check(driver, driver->event_destroy(completions[i]),
                              "cuEventDestroy(async staging)"))
                result = 1;
            if (streams[i] &&
                !driver_check(driver, driver->stream_destroy(streams[i]),
                              "cuStreamDestroy(async staging)"))
                result = 1;
            if (device_outputs[i] &&
                !driver_check(driver, driver->mem_free(device_outputs[i]),
                              "cuMemFree(async outputs)"))
                result = 1;
            if (device_rows[i] &&
                !driver_check(driver, driver->mem_free(device_rows[i]),
                              "cuMemFree(async rows)"))
                result = 1;
        }
        if (pool.slots &&
            pinned_staging_pool_destroy(&pool) != PINNED_STAGING_OK)
            result = 1;
        if (device_indices &&
            !driver_check(driver, driver->mem_free(device_indices),
                          "cuMemFree(async indices)"))
            result = 1;
        if (module &&
            !driver_check(driver, driver->module_unload(module),
                          "cuModuleUnload(async staging)"))
            result = 1;
    }
    free(actual);
    free(actual_rows);
    free(expected);
    free(indices);
    free(table);
    if (result == 0) puts("Bounded asynchronous staging pipeline: PASS");
    return result;
}

int main(int argc, char **argv) {
    enum { COPY_BYTES = 512, PAGE_BYTES = 4096 };
    const int attribute_cc_major = 75;
    const int attribute_cc_minor = 76;
    cuda_driver driver;
    cuda_host_backend host_backend;
    pinned_staging_backend pool_backend;
    pinned_staging_pool pool = {0};
    pinned_staging_lease lease = {0};
    CUdevice device;
    CUdeviceptr device_buffer = 0;
    char device_name[128] = {0};
    int cc_major = 0;
    int cc_minor = 0;
    int mapped_read_mode = 0;
    int benchmark_mode = 0;
    int async_staging_mode = 0;
    uint8_t expected[COPY_BYTES];
    uint8_t actual[COPY_BYTES];
    int result = 1;
    size_t index;

    if (argc == 2 && strcmp(argv[1], "--mapped-read") == 0)
        mapped_read_mode = 1;
    else if (argc == 2 && strcmp(argv[1], "--benchmark-mapped-read") == 0)
        benchmark_mode = 1;
    else if (argc == 2 && strcmp(argv[1], "--async-staging-pipeline") == 0)
        async_staging_mode = 1;
    else if (argc != 1) {
        fprintf(stderr, "usage: test_pinned_staging_cuda [--mapped-read | --benchmark-mapped-read | --async-staging-pipeline]\n");
        return 2;
    }
    memset(&host_backend, 0, sizeof(host_backend));
    if (!getenv("CUDA_VISIBLE_DEVICES") ||
        strcmp(getenv("CUDA_VISIBLE_DEVICES"),
               "GPU-027a17b6-6c89-5218-6011-b90f4980362d") != 0) {
        fprintf(stderr, "CUDA_VISIBLE_DEVICES must select the T5500 GPU1 UUID\n");
        return 2;
    }
    if (!load_driver(&driver)) return 2;
    if (!driver_check(&driver, driver.init(0), "cuInit") ||
        !driver_check(&driver, driver.device_get(&device, 0), "cuDeviceGet") ||
        !driver_check(&driver, driver.device_get_name(device_name, sizeof(device_name),
                                             device),
                      "cuDeviceGetName") ||
        !driver_check(&driver, driver.device_get_attribute(&cc_major,
                                                  attribute_cc_major, device),
                      "cuDeviceGetAttribute(CC major)") ||
        !driver_check(&driver, driver.device_get_attribute(&cc_minor,
                                                  attribute_cc_minor, device),
                      "cuDeviceGetAttribute(CC minor)"))
        goto cleanup;
    printf("visible_device=%s compute_capability=%d.%d visible_filter=%s\n",
           device_name, cc_major, cc_minor, getenv("CUDA_VISIBLE_DEVICES"));
    if (cc_major != 7 || cc_minor != 0) {
        fprintf(stderr, "expected the T5500 V100 CC7.0 route\n");
        goto cleanup;
    }
    if (!driver_check(&driver, driver.context_create(
                          &host_backend.context,
                          (mapped_read_mode || benchmark_mode)
                              ? CUDA_CONTEXT_MAP_HOST
                              : 0,
                          device),
                      "cuCtxCreate"))
        goto cleanup;
    if (!load_host_registration_symbols(driver.library, &host_backend))
        goto cleanup;
    pool_backend.context = &host_backend;
    pool_backend.allocate = host_allocate;
    pool_backend.register_host = host_register;
    pool_backend.unregister_host = host_unregister;
    pool_backend.deallocate = host_deallocate;
    if (benchmark_mode) {
        if (run_mapped_read_benchmark(&driver, &host_backend, device) != 0)
            goto cleanup;
        result = 0;
        goto cleanup;
    }
    if (async_staging_mode) {
        if (run_async_staging_pipeline(&driver, &host_backend) != 0)
            goto cleanup;
        result = 0;
        goto cleanup;
    }
    if (mapped_read_mode) {
        if (run_mapped_file_read(&driver, &host_backend, device) != 0)
            goto cleanup;
        result = 0;
        goto cleanup;
    }
    if (pinned_staging_pool_init(&pool, &pool_backend, PAGE_BYTES, 1,
                                 PAGE_BYTES) != PINNED_STAGING_OK ||
        pinned_staging_acquire(&pool, COPY_BYTES, &lease) != PINNED_STAGING_OK) {
        fprintf(stderr, "bounded CUDA host registration failed\n");
        goto cleanup;
    }
    for (index = 0; index < sizeof(expected); ++index)
        expected[index] = (uint8_t)(index * 17u + 3u);
    memcpy(lease.address, expected, sizeof(expected));
    if (!driver_check(&driver, driver.mem_alloc(&device_buffer, COPY_BYTES),
                      "cuMemAlloc") ||
        !driver_check(&driver, driver.copy_h_to_d(device_buffer, lease.address,
                                         COPY_BYTES),
                      "cuMemcpyHtoD") ||
        !driver_check(&driver, driver.copy_d_to_h(actual, device_buffer, COPY_BYTES),
                      "cuMemcpyDtoH") ||
        memcmp(expected, actual, sizeof(expected)) != 0) {
        fprintf(stderr, "registered staging copy parity failed\n");
        goto cleanup;
    }
    printf("registered_bytes=%zu peak_registered_bytes=%zu copied_bytes=%d parity=PASS\n",
           pool.pinned_bytes, pool.peak_pinned_bytes, COPY_BYTES);
    result = 0;

cleanup:
    if (lease.address && pinned_staging_release(&pool, &lease) !=
                             PINNED_STAGING_OK)
        result = 1;
    if (pool.slots && pinned_staging_pool_destroy(&pool) != PINNED_STAGING_OK)
        result = 1;
    if (device_buffer && !driver_check(&driver, driver.mem_free(device_buffer),
                                       "cuMemFree"))
        result = 1;
    if (host_backend.context &&
        !driver_check(&driver, driver.context_destroy(host_backend.context),
                      "cuCtxDestroy"))
        result = 1;
    if (driver.library) dlclose(driver.library);
    if (result == 0) puts("Bounded V100 host registration and copy: PASS");
    return result;
}
