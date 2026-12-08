#define _POSIX_C_SOURCE 200809L

#include "../shared/expert_device_promotion.h"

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
    unsigned char bytes[16];
} CUuuid;

typedef struct {
    void *library;
    CUresult (*init)(unsigned int);
    CUresult (*device_get)(CUdevice *, int);
    CUresult (*device_get_uuid)(CUuuid *, CUdevice);
    CUresult (*context_create)(CUcontext *, unsigned int, CUdevice);
    CUresult (*context_destroy)(CUcontext);
    CUresult (*mem_alloc)(CUdeviceptr *, size_t);
    CUresult (*mem_free)(CUdeviceptr);
    CUresult (*copy_h_to_d)(CUdeviceptr, const void *, size_t);
    CUresult (*copy_d_to_h)(void *, CUdeviceptr, size_t);
    CUresult (*context_synchronize)(void);
} cuda_driver;

typedef struct {
    cuda_driver *driver;
} cuda_backend_context;

#define LOAD_SYMBOL(driver, field, symbol)                                  \
    do {                                                                      \
        *(void **)(&(driver)->field) = dlsym((driver)->library, (symbol));    \
        if (!(driver)->field) {                                               \
            fprintf(stderr, "missing CUDA Driver symbol %s\n", (symbol));  \
            return 0;                                                         \
        }                                                                     \
    } while (0)

static int load_driver(cuda_driver *driver) {
    memset(driver, 0, sizeof(*driver));
    driver->library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver->library) return 0;
    LOAD_SYMBOL(driver, init, "cuInit");
    LOAD_SYMBOL(driver, device_get, "cuDeviceGet");
    LOAD_SYMBOL(driver, device_get_uuid, "cuDeviceGetUuid");
    LOAD_SYMBOL(driver, context_create, "cuCtxCreate_v2");
    LOAD_SYMBOL(driver, context_destroy, "cuCtxDestroy_v2");
    LOAD_SYMBOL(driver, mem_alloc, "cuMemAlloc_v2");
    LOAD_SYMBOL(driver, mem_free, "cuMemFree_v2");
    LOAD_SYMBOL(driver, copy_h_to_d, "cuMemcpyHtoD_v2");
    LOAD_SYMBOL(driver, copy_d_to_h, "cuMemcpyDtoH_v2");
    LOAD_SYMBOL(driver, context_synchronize, "cuCtxSynchronize");
    return 1;
}

static int uuid_matches(CUuuid uuid) {
    static const char expected[] = "027a17b66c8952186011b90f4980362d";
    char actual[33];
    size_t i;
    for (i = 0; i < sizeof(uuid.bytes); ++i)
        (void)snprintf(actual + i * 2, sizeof(actual) - i * 2, "%02x",
                       uuid.bytes[i]);
    actual[32] = '\0';
    if (strcmp(actual, expected) != 0) {
        fprintf(stderr, "visible CUDA device UUID mismatch: %s\n", actual);
        return 0;
    }
    return 1;
}

static int cuda_allocate(void *context, size_t byte_count,
                         uint64_t *address) {
    cuda_backend_context *backend = context;
    return backend->driver->mem_alloc(address, byte_count) == 0;
}

static int cuda_copy_from_host(void *context, uint64_t address,
                               const void *source, size_t byte_count) {
    cuda_backend_context *backend = context;
    return backend->driver->copy_h_to_d(address, source, byte_count) == 0;
}

static int cuda_synchronize(void *context) {
    cuda_backend_context *backend = context;
    return backend->driver->context_synchronize() == 0;
}

static void cuda_release(void *context, uint64_t address, size_t byte_count) {
    cuda_backend_context *backend = context;
    (void)byte_count;
    (void)backend->driver->mem_free(address);
}

int main(void) {
    enum { BYTE_COUNT = 4096 };
    cuda_driver driver;
    CUdevice device;
    CUuuid uuid;
    CUcontext context = NULL;
    cuda_backend_context backend_context = {&driver};
    expert_device_promotion_backend backend = {
        &backend_context, cuda_allocate, cuda_copy_from_host,
        cuda_synchronize, cuda_release};
    expert_residency_registry registry = {0};
    expert_host_stager stager = {0};
    expert_device_promoter promoter = {0};
    expert_residency_id id = {0x51313361u, 0, 0};
    expert_residency_descriptor descriptor = {id, BYTE_COUNT, 1, 0};
    expert_device_lease device_lease = {0};
    expert_residency_snapshot snapshot;
    unsigned char source[BYTE_COUNT];
    unsigned char actual[BYTE_COUNT];
    size_t i;
    int success = 0;

    memset(&driver, 0, sizeof(driver));
    if (!load_driver(&driver) || driver.init(0) != 0 ||
        driver.device_get(&device, 0) != 0 ||
        driver.device_get_uuid(&uuid, device) != 0 || !uuid_matches(uuid))
        goto cleanup;
    for (i = 0; i < sizeof(source); ++i)
        source[i] = (unsigned char)((i * 73u + (i >> 3) + 19u) & 0xffu);
    if (expert_residency_init(&registry, 1, 2) != EXPERT_RESIDENCY_OK ||
        expert_residency_register(&registry, &descriptor) !=
            EXPERT_RESIDENCY_OK ||
        expert_host_stager_init(&stager, &registry, 1, BYTE_COUNT, NULL) !=
            EXPERT_HOST_STAGING_OK ||
        expert_host_stager_stage(&stager, id, source, sizeof(source), 0,
                                 sizeof(source)) != EXPERT_HOST_STAGING_OK ||
        driver.context_create(&context, 0, device) != 0 ||
        expert_device_promoter_init(&promoter, &registry, &stager, 0, 1,
                                    BYTE_COUNT, &backend) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_device_promoter_promote(&promoter, id) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_device_promoter_acquire(&promoter, id, &device_lease) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        driver.copy_d_to_h(actual, device_lease.device_address, BYTE_COUNT) !=
            0 ||
        driver.context_synchronize() != 0 ||
        memcmp(actual, source, BYTE_COUNT) != 0 ||
        expert_device_promoter_release(&promoter, &device_lease) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.tier != EXPERT_RESIDENCY_GPU_VRAM || snapshot.device_id != 0)
        goto cleanup;

    if (expert_device_promoter_evict(&promoter, id) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_device_promoter_destroy(&promoter) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        driver.context_destroy(context) != 0)
        goto cleanup;
    context = NULL;
    if (expert_host_stager_destroy(&stager) != EXPERT_HOST_STAGING_OK ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_OK)
        goto cleanup;
    success = 1;

cleanup:
    if (device_lease.residency.lease_id && promoter.implementation)
        (void)expert_device_promoter_release(&promoter, &device_lease);
    if (!success) {
        if (promoter.implementation) {
            if (expert_residency_get_snapshot(&registry, id, &snapshot) ==
                    EXPERT_RESIDENCY_OK &&
                snapshot.state == EXPERT_RESIDENCY_READY &&
                snapshot.tier == EXPERT_RESIDENCY_GPU_VRAM)
                (void)expert_device_promoter_evict(&promoter, id);
            (void)expert_device_promoter_destroy(&promoter);
        }
    }
    if (context && driver.context_destroy) (void)driver.context_destroy(context);
    if (!success) {
        if (stager.implementation) {
            if (expert_residency_get_snapshot(&registry, id, &snapshot) ==
                    EXPERT_RESIDENCY_OK &&
                snapshot.state == EXPERT_RESIDENCY_READY &&
                snapshot.tier == EXPERT_RESIDENCY_HOST_RAM)
                (void)expert_host_stager_evict(&stager, id);
            (void)expert_host_stager_destroy(&stager);
        }
        if (registry.implementation) (void)expert_residency_destroy(&registry);
        fprintf(stderr, "bounded GPU1 expert promotion smoke: FAIL\n");
    } else {
        puts("Bounded GPU1 expert promotion lifecycle: PASS (4096-byte parity)");
    }
    if (driver.library) (void)dlclose(driver.library);
    return success ? 0 : 1;
}
