#include "../shared/expert_host_staging.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int fail_next_allocation;
    size_t active_allocations;
} fake_allocator_state;

static void *fake_allocate(void *context, size_t byte_count) {
    fake_allocator_state *state = context;
    void *allocation;
    if (state->fail_next_allocation) {
        state->fail_next_allocation = 0;
        return NULL;
    }
    allocation = malloc(byte_count);
    if (allocation) ++state->active_allocations;
    return allocation;
}

static void fake_release(void *context, void *allocation, size_t byte_count) {
    fake_allocator_state *state = context;
    (void)byte_count;
    free(allocation);
    --state->active_allocations;
}

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static int test_bounds_capacity_retry_and_lifetime(void) {
    expert_residency_registry registry = {0};
    expert_host_stager stager = {0};
    fake_allocator_state allocator_state = {0};
    expert_host_staging_allocator allocator = {
        &allocator_state, fake_allocate, fake_release};
    expert_residency_id ids[3] = {{9, 2, 1}, {9, 2, 2}, {9, 2, 3}};
    expert_residency_descriptor descriptors[3] = {
        {ids[0], 16, 12, 3}, {ids[1], 16, 12, 2}, {ids[2], 16, 12, 1}};
    expert_host_staging_lease lease = {0};
    expert_host_staging_lease copied;
    expert_host_staging_stats stats;
    unsigned char source[48];
    size_t i;
    for (i = 0; i < sizeof(source); ++i) source[i] = (unsigned char)(i * 3u + 1u);

    if (expert_residency_init(&registry, 3, 8) != EXPERT_RESIDENCY_OK ||
        expert_host_stager_init(&stager, &registry, 2, 32, &allocator) !=
            EXPERT_HOST_STAGING_OK)
        return fail("initialize bounded host expert store");
    for (i = 0; i < 3; ++i) {
        if (expert_residency_register(&registry, &descriptors[i]) !=
            EXPERT_RESIDENCY_OK)
            return fail("register expert descriptors");
    }
    if (expert_host_stager_stage(&stager, ids[0], source, sizeof(source), 40,
                                16) != EXPERT_HOST_STAGING_INVALID ||
        expert_host_stager_stage(&stager, ids[0], source, sizeof(source), 0,
                                15) != EXPERT_HOST_STAGING_INVALID)
        return fail("reject source bounds and descriptor-size mismatch");
    allocator_state.fail_next_allocation = 1;
    if (expert_host_stager_stage(&stager, ids[0], source, sizeof(source), 8,
                                16) != EXPERT_HOST_STAGING_BACKEND ||
        expert_residency_get_snapshot(&registry, ids[0],
                                      &(expert_residency_snapshot){0}) !=
            EXPERT_RESIDENCY_OK)
        return fail("roll back failed allocation while preserving registry");
    {
        expert_residency_snapshot snapshot;
        if (expert_residency_get_snapshot(&registry, ids[0], &snapshot) !=
                EXPERT_RESIDENCY_OK ||
            snapshot.state != EXPERT_RESIDENCY_FAILED)
            return fail("record a retryable host allocation failure");
    }
    if (expert_host_stager_stage(&stager, ids[0], source, sizeof(source), 8,
                                16) != EXPERT_HOST_STAGING_OK ||
        expert_host_stager_stage(&stager, ids[1], source, sizeof(source), 0,
                                16) != EXPERT_HOST_STAGING_OK ||
        expert_host_stager_stage(&stager, ids[2], source, sizeof(source), 16,
                                16) != EXPERT_HOST_STAGING_CAPACITY ||
        expert_host_stager_acquire(&stager, ids[0], &lease) !=
            EXPERT_HOST_STAGING_OK ||
        lease.byte_count != 16 ||
        memcmp(lease.bytes, source + 8, 16) != 0 ||
        expert_host_stager_evict(&stager, ids[0]) != EXPERT_HOST_STAGING_BUSY)
        return fail("stage exact bytes within budgets and pin on acquire");
    copied = lease;
    if (expert_host_stager_release(&stager, &lease) != EXPERT_HOST_STAGING_OK ||
        expert_host_stager_release(&stager, &copied) !=
            EXPERT_HOST_STAGING_INVALID ||
        expert_host_stager_evict(&stager, ids[0]) != EXPERT_HOST_STAGING_OK ||
        expert_host_stager_stage(&stager, ids[2], source, sizeof(source), 16,
                                 16) != EXPERT_HOST_STAGING_OK ||
        expert_host_stager_get_stats(&stager, &stats) !=
            EXPERT_HOST_STAGING_OK ||
        stats.slot_capacity != 2 || stats.byte_capacity != 32 ||
        stats.resident_slots != 2 || stats.bytes_reserved != 32 ||
        stats.peak_bytes_reserved != 32 || stats.successful_loads != 3 ||
        stats.allocation_failures != 1 || stats.evictions != 1 ||
        stats.in_flight_references != 0 ||
        expert_host_stager_evict(&stager, ids[1]) != EXPERT_HOST_STAGING_OK ||
        expert_host_stager_evict(&stager, ids[2]) != EXPERT_HOST_STAGING_OK ||
        allocator_state.active_allocations != 0 ||
        expert_host_stager_destroy(&stager) != EXPERT_HOST_STAGING_OK ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_OK)
        return fail("release host budget and destroy after all evictions");
    return 0;
}

typedef struct {
    expert_host_stager *stager;
    expert_residency_id id;
    int failed;
} thread_request;

static void *acquire_release_host_rows(void *argument) {
    thread_request *request = argument;
    unsigned int iteration;
    for (iteration = 0; iteration < 300; ++iteration) {
        expert_host_staging_lease lease = {0};
        if (expert_host_stager_acquire(request->stager, request->id, &lease) !=
                EXPERT_HOST_STAGING_OK ||
            expert_host_stager_release(request->stager, &lease) !=
                EXPERT_HOST_STAGING_OK) {
            request->failed = 1;
            return NULL;
        }
    }
    return NULL;
}

static int test_concurrent_leases(void) {
    enum { THREAD_COUNT = 8 };
    expert_residency_registry registry = {0};
    expert_host_stager stager = {0};
    expert_residency_id id = {11, 1, 7};
    expert_residency_descriptor descriptor = {id, 8, 8, 0};
    expert_host_staging_stats stats;
    unsigned char source[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    thread_request requests[THREAD_COUNT];
    pthread_t threads[THREAD_COUNT];
    size_t i;
    if (expert_residency_init(&registry, 1, THREAD_COUNT) !=
            EXPERT_RESIDENCY_OK ||
        expert_host_stager_init(&stager, &registry, 1, sizeof(source), NULL) !=
            EXPERT_HOST_STAGING_OK ||
        expert_residency_register(&registry, &descriptor) !=
            EXPERT_RESIDENCY_OK ||
        expert_host_stager_stage(&stager, id, source, sizeof(source), 0,
                                 sizeof(source)) != EXPERT_HOST_STAGING_OK)
        return fail("initialize host stager for concurrent callers");
    for (i = 0; i < THREAD_COUNT; ++i) {
        requests[i] = (thread_request){&stager, id, 0};
        if (pthread_create(&threads[i], NULL, acquire_release_host_rows,
                           &requests[i]) != 0)
            return fail("create concurrent host staging caller");
    }
    for (i = 0; i < THREAD_COUNT; ++i) {
        if (pthread_join(threads[i], NULL) != 0 || requests[i].failed)
            return fail("join concurrent host staging caller");
    }
    if (expert_host_stager_get_stats(&stager, &stats) !=
            EXPERT_HOST_STAGING_OK ||
        stats.in_flight_references ||
        expert_host_stager_evict(&stager, id) != EXPERT_HOST_STAGING_OK ||
        expert_host_stager_destroy(&stager) != EXPERT_HOST_STAGING_OK ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_OK)
        return fail("balance concurrent leases before host eviction");
    return 0;
}

int main(void) {
    if (test_bounds_capacity_retry_and_lifetime() || test_concurrent_leases())
        return 1;
    puts("Bounded cold-to-host expert staging: PASS");
    return 0;
}
