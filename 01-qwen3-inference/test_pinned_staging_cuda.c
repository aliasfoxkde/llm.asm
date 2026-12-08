#define _POSIX_C_SOURCE 200112L

#include "../shared/pinned_staging_pool.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef uint64_t CUdeviceptr;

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
    return backend->mem_host_register(address, size, 1u);
}

static int host_unregister(void *context, void *address) {
    cuda_host_backend *backend = context;
    return backend->mem_host_unregister(address);
}

static void host_deallocate(void *context, void *address) {
    (void)context;
    free(address);
}

static int driver_check(CUresult result, const char *operation) {
    if (result == 0) return 1;
    fprintf(stderr, "%s failed with CUDA Driver API result %d\n", operation,
            result);
    return 0;
}

int main(void) {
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
    uint8_t expected[COPY_BYTES];
    uint8_t actual[COPY_BYTES];
    int result = 1;
    size_t index;

    memset(&host_backend, 0, sizeof(host_backend));
    if (!getenv("CUDA_VISIBLE_DEVICES") ||
        strcmp(getenv("CUDA_VISIBLE_DEVICES"),
               "GPU-027a17b6-6c89-5218-6011-b90f4980362d") != 0) {
        fprintf(stderr, "CUDA_VISIBLE_DEVICES must select the T5500 GPU1 UUID\n");
        return 2;
    }
    if (!load_driver(&driver)) return 2;
    if (!driver_check(driver.init(0), "cuInit") ||
        !driver_check(driver.device_get(&device, 0), "cuDeviceGet") ||
        !driver_check(driver.device_get_name(device_name, sizeof(device_name),
                                             device),
                      "cuDeviceGetName") ||
        !driver_check(driver.device_get_attribute(&cc_major,
                                                  attribute_cc_major, device),
                      "cuDeviceGetAttribute(CC major)") ||
        !driver_check(driver.device_get_attribute(&cc_minor,
                                                  attribute_cc_minor, device),
                      "cuDeviceGetAttribute(CC minor)"))
        goto cleanup;
    printf("visible_device=%s compute_capability=%d.%d visible_filter=%s\n",
           device_name, cc_major, cc_minor, getenv("CUDA_VISIBLE_DEVICES"));
    if (cc_major != 7 || cc_minor != 0) {
        fprintf(stderr, "expected the T5500 V100 CC7.0 route\n");
        goto cleanup;
    }
    if (!driver_check(driver.context_create(&host_backend.context, 0, device),
                      "cuCtxCreate"))
        goto cleanup;
    if (!load_host_registration_symbols(driver.library, &host_backend))
        goto cleanup;
    pool_backend.context = &host_backend;
    pool_backend.allocate = host_allocate;
    pool_backend.register_host = host_register;
    pool_backend.unregister_host = host_unregister;
    pool_backend.deallocate = host_deallocate;
    if (pinned_staging_pool_init(&pool, &pool_backend, PAGE_BYTES, 1,
                                 PAGE_BYTES) != PINNED_STAGING_OK ||
        pinned_staging_acquire(&pool, COPY_BYTES, &lease) != PINNED_STAGING_OK) {
        fprintf(stderr, "bounded CUDA host registration failed\n");
        goto cleanup;
    }
    for (index = 0; index < sizeof(expected); ++index)
        expected[index] = (uint8_t)(index * 17u + 3u);
    memcpy(lease.address, expected, sizeof(expected));
    if (!driver_check(driver.mem_alloc(&device_buffer, COPY_BYTES),
                      "cuMemAlloc") ||
        !driver_check(driver.copy_h_to_d(device_buffer, lease.address,
                                         COPY_BYTES),
                      "cuMemcpyHtoD") ||
        !driver_check(driver.copy_d_to_h(actual, device_buffer, COPY_BYTES),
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
    if (device_buffer && !driver_check(driver.mem_free(device_buffer),
                                       "cuMemFree"))
        result = 1;
    if (host_backend.context &&
        !driver_check(driver.context_destroy(host_backend.context),
                      "cuCtxDestroy"))
        result = 1;
    if (driver.library) dlclose(driver.library);
    if (result == 0) puts("Bounded V100 host registration and copy: PASS");
    return result;
}
