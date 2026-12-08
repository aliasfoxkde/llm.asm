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
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef uint64_t CUdeviceptr;
typedef void *CUmodule;
typedef void *CUfunction;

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
    LOAD_DRIVER_SYMBOL(driver, copy_d_to_h, "cuMemcpyDtoH_v2");
    LOAD_DRIVER_SYMBOL(driver, host_get_device_pointer,
                       "cuMemHostGetDevicePointer_v2");
    LOAD_DRIVER_SYMBOL(driver, module_load_data, "cuModuleLoadData");
    LOAD_DRIVER_SYMBOL(driver, module_get_function, "cuModuleGetFunction");
    LOAD_DRIVER_SYMBOL(driver, module_unload, "cuModuleUnload");
    LOAD_DRIVER_SYMBOL(driver, launch_kernel, "cuLaunchKernel");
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
    uint8_t expected[COPY_BYTES];
    uint8_t actual[COPY_BYTES];
    int result = 1;
    size_t index;

    if (argc == 2 && strcmp(argv[1], "--mapped-read") == 0)
        mapped_read_mode = 1;
    else if (argc != 1) {
        fprintf(stderr, "usage: test_pinned_staging_cuda [--mapped-read]\n");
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
                          mapped_read_mode ? CUDA_CONTEXT_MAP_HOST : 0,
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
