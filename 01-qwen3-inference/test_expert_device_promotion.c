#include "../shared/expert_device_promotion.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    unsigned int fail_operation;
    size_t active_allocations;
    size_t allocations;
    size_t releases;
} fake_device;

static int fake_allocate(void *context, size_t byte_count, uint64_t *address) {
    fake_device *device = context;
    void *allocation;
    if (device->fail_operation == 1) {
        device->fail_operation = 0;
        return 0;
    }
    allocation = malloc(byte_count);
    if (!allocation) return 0;
    *address = (uint64_t)(uintptr_t)allocation;
    ++device->active_allocations;
    ++device->allocations;
    return 1;
}

static int fake_copy(void *context, uint64_t address, const void *source,
                     size_t byte_count) {
    fake_device *device = context;
    if (device->fail_operation == 2) {
        device->fail_operation = 0;
        return 0;
    }
    memcpy((void *)(uintptr_t)address, source, byte_count);
    return 1;
}

static int fake_synchronize(void *context) {
    fake_device *device = context;
    if (device->fail_operation == 3) {
        device->fail_operation = 0;
        return 0;
    }
    return 1;
}

static void fake_release(void *context, uint64_t address, size_t byte_count) {
    fake_device *device = context;
    (void)byte_count;
    free((void *)(uintptr_t)address);
    --device->active_allocations;
    ++device->releases;
}

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static int test_failure_rollback(void) {
    enum { BYTE_COUNT = 64 };
    expert_residency_registry registry = {0};
    expert_host_stager host = {0};
    expert_device_promoter promoter = {0};
    expert_residency_id id = {21, 4, 7};
    expert_residency_descriptor descriptor = {id, BYTE_COUNT, 12, 3};
    fake_device device = {0};
    expert_device_promotion_backend backend = {
        &device, fake_allocate, fake_copy, fake_synchronize, fake_release};
    expert_residency_snapshot snapshot;
    expert_host_staging_lease host_lease = {0};
    expert_device_promotion_stats stats;
    unsigned char source[BYTE_COUNT];
    unsigned int failure;
    size_t i;
    for (i = 0; i < BYTE_COUNT; ++i) source[i] = (unsigned char)(i * 17u + 9u);

    if (expert_residency_init(&registry, 1, 8) != EXPERT_RESIDENCY_OK ||
        expert_residency_register(&registry, &descriptor) !=
            EXPERT_RESIDENCY_OK ||
        expert_host_stager_init(&host, &registry, 1, BYTE_COUNT, NULL) !=
            EXPERT_HOST_STAGING_OK ||
        expert_host_stager_stage(&host, id, source, sizeof(source), 0,
                                 BYTE_COUNT) != EXPERT_HOST_STAGING_OK ||
        expert_device_promoter_init(&promoter, &registry, &host, 0, 1,
                                    BYTE_COUNT, &backend) !=
            EXPERT_DEVICE_PROMOTION_OK)
        return fail("initialize fake device promotion lifecycle");

    for (failure = 1; failure <= 3; ++failure) {
        device.fail_operation = failure;
        if (expert_device_promoter_promote(&promoter, id) !=
                EXPERT_DEVICE_PROMOTION_BACKEND ||
            expert_residency_get_snapshot(&registry, id, &snapshot) !=
                EXPERT_RESIDENCY_OK ||
            snapshot.state != EXPERT_RESIDENCY_READY ||
            snapshot.tier != EXPERT_RESIDENCY_HOST_RAM ||
            snapshot.in_flight_references ||
            expert_device_promoter_get_stats(&promoter, &stats) !=
                EXPERT_DEVICE_PROMOTION_OK ||
            stats.resident_slots || stats.bytes_reserved ||
            expert_host_stager_acquire(&host, id, &host_lease) !=
                EXPERT_HOST_STAGING_OK ||
            memcmp(host_lease.bytes, source, BYTE_COUNT) != 0 ||
            expert_host_stager_release(&host, &host_lease) !=
                EXPERT_HOST_STAGING_OK)
            return fail("rollback allocation/copy/fence failure to host tier");
    }
    if (device.active_allocations || device.allocations != 2 ||
        device.releases != 2 ||
        expert_device_promoter_destroy(&promoter) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_host_stager_evict(&host, id) != EXPERT_HOST_STAGING_OK ||
        expert_host_stager_destroy(&host) != EXPERT_HOST_STAGING_OK ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_OK)
        return fail("clean fake allocations and destroy failed-promotion test");
    return 0;
}

typedef struct {
    expert_device_promoter *promoter;
    expert_residency_id id;
    int failed;
} acquire_request;

static void *acquire_release_loop(void *argument) {
    acquire_request *request = argument;
    unsigned int i;
    for (i = 0; i < 200; ++i) {
        expert_device_lease lease = {0};
        if (expert_device_promoter_acquire(request->promoter, request->id,
                                           &lease) !=
                EXPERT_DEVICE_PROMOTION_OK ||
            expert_device_promoter_release(request->promoter, &lease) !=
                EXPERT_DEVICE_PROMOTION_OK) {
            request->failed = 1;
            return NULL;
        }
    }
    return NULL;
}

static int test_success_lease_capacity_and_evict(void) {
    enum { BYTE_COUNT = 64, THREADS = 6 };
    expert_residency_registry registry = {0};
    expert_host_stager host = {0};
    expert_device_promoter promoter = {0};
    expert_residency_id id = {22, 5, 8};
    expert_residency_descriptor descriptor = {id, BYTE_COUNT, 13, 2};
    fake_device device = {0};
    expert_device_promotion_backend backend = {
        &device, fake_allocate, fake_copy, fake_synchronize, fake_release};
    expert_device_lease lease = {0};
    expert_device_lease copied;
    expert_device_promotion_stats stats;
    expert_host_staging_stats host_stats;
    unsigned char source[BYTE_COUNT];
    pthread_t threads[THREADS];
    acquire_request requests[THREADS];
    size_t i;
    for (i = 0; i < BYTE_COUNT; ++i) source[i] = (unsigned char)(255u - i * 3u);

    if (expert_residency_init(&registry, 1, THREADS + 2) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_register(&registry, &descriptor) !=
            EXPERT_RESIDENCY_OK ||
        expert_host_stager_init(&host, &registry, 1, BYTE_COUNT, NULL) !=
            EXPERT_HOST_STAGING_OK ||
        expert_host_stager_stage(&host, id, source, sizeof(source), 0,
                                 BYTE_COUNT) != EXPERT_HOST_STAGING_OK ||
        expert_device_promoter_init(&promoter, &registry, &host, 0, 1,
                                    BYTE_COUNT, &backend) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_device_promoter_promote(&promoter, id) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_host_stager_get_stats(&host, &host_stats) !=
            EXPERT_HOST_STAGING_OK ||
        host_stats.resident_slots || host_stats.replica_slots != 1 ||
        host_stats.bytes_reserved != BYTE_COUNT ||
        expert_host_stager_acquire(&host, id,
                                   &(expert_host_staging_lease){0}) !=
            EXPERT_HOST_STAGING_RESIDENCY ||
        expert_device_promoter_acquire(&promoter, id, &lease) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        lease.byte_count != BYTE_COUNT ||
        memcmp((const void *)(uintptr_t)lease.device_address, source,
               BYTE_COUNT) != 0 ||
        expert_device_promoter_evict(&promoter, id) !=
            EXPERT_DEVICE_PROMOTION_BUSY)
        return fail("promote and pin exact device bytes");
    copied = lease;
    if (expert_device_promoter_release(&promoter, &lease) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_device_promoter_release(&promoter, &copied) !=
            EXPERT_DEVICE_PROMOTION_INVALID)
        return fail("reject copied device lease token");
    for (i = 0; i < THREADS; ++i) {
        requests[i] = (acquire_request){&promoter, id, 0};
        if (pthread_create(&threads[i], NULL, acquire_release_loop,
                           &requests[i]) != 0)
            return fail("create concurrent device lease caller");
    }
    for (i = 0; i < THREADS; ++i)
        if (pthread_join(threads[i], NULL) != 0 || requests[i].failed)
            return fail("join concurrent device lease caller");
    if (expert_device_promoter_get_stats(&promoter, &stats) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        stats.slot_capacity != 1 || stats.byte_capacity != BYTE_COUNT ||
        stats.resident_slots != 1 || stats.bytes_reserved != BYTE_COUNT ||
        stats.peak_bytes_reserved != BYTE_COUNT ||
        stats.successful_promotions != 1 || stats.evictions ||
        stats.in_flight_references ||
        expert_device_promoter_evict(&promoter, id) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        device.active_allocations || device.allocations != 1 ||
        device.releases != 1 ||
        expert_device_promoter_destroy(&promoter) !=
            EXPERT_DEVICE_PROMOTION_OK ||
        expert_host_stager_get_stats(&host, &(expert_host_staging_stats){0}) !=
            EXPERT_HOST_STAGING_OK ||
        expert_host_stager_destroy(&host) != EXPERT_HOST_STAGING_OK ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_OK)
        return fail("evict device and retained host replica");
    return 0;
}

int main(void) {
    if (test_failure_rollback() || test_success_lease_capacity_and_evict())
        return 1;
    puts("Bounded expert device promotion lifecycle: PASS");
    return 0;
}
