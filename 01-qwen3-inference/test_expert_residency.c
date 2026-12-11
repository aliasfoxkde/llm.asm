#include "../shared/expert_residency.h"

#include <stdio.h>
#include <string.h>
#include <pthread.h>

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static const char *state_name(expert_residency_state state) {
    switch (state) {
    case EXPERT_RESIDENCY_COLD: return "COLD";
    case EXPERT_RESIDENCY_LOADING: return "LOADING";
    case EXPERT_RESIDENCY_READY: return "READY";
    case EXPERT_RESIDENCY_EVICTING: return "EVICTING";
    case EXPERT_RESIDENCY_FAILED: return "FAILED";
    case EXPERT_RESIDENCY_MOVING: return "MOVING";
    default: return "INVALID";
    }
}

static const char *tier_name(expert_residency_tier tier) {
    switch (tier) {
    case EXPERT_RESIDENCY_COLD_FILE: return "COLD_FILE";
    case EXPERT_RESIDENCY_HOST_RAM: return "HOST_RAM";
    case EXPERT_RESIDENCY_GPU_VRAM: return "GPU_VRAM";
    default: return "INVALID";
    }
}

static int test_lifecycle_and_diagnostic(void) {
    expert_residency_registry registry = {0};
    expert_residency_id id = {17, 4, 9};
    expert_residency_descriptor descriptor = {id, 12 * 1024 * 1024, 24, 7};
    expert_residency_snapshot snapshot;
    expert_residency_lease first = {0};
    expert_residency_lease copied;

    if (expert_residency_init(&registry, 2, 1) != EXPERT_RESIDENCY_OK ||
        expert_residency_register(&registry, &descriptor) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_register(&registry, &descriptor) !=
            EXPERT_RESIDENCY_STATE ||
        expert_residency_acquire(&registry, id, &first) !=
            EXPERT_RESIDENCY_STATE)
        return fail("initialize unique cold expert metadata");
    if (expert_residency_begin_load(&registry, id, EXPERT_RESIDENCY_GPU_VRAM,
                                    7) != EXPERT_RESIDENCY_OK ||
        expert_residency_begin_load(&registry, id, EXPERT_RESIDENCY_HOST_RAM,
                                    0) != EXPERT_RESIDENCY_STATE ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_LOADING ||
        snapshot.tier != EXPERT_RESIDENCY_COLD_FILE ||
        snapshot.target_tier != EXPERT_RESIDENCY_GPU_VRAM ||
        snapshot.target_device_id != 7 ||
        expert_residency_finish_load(&registry, id, 1) !=
            EXPERT_RESIDENCY_OK)
        return fail("track a GPU load before publishing residency");
    if (expert_residency_acquire(&registry, id, &first) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_acquire(&registry, id, &(expert_residency_lease){0}) !=
            EXPERT_RESIDENCY_BUSY ||
        expert_residency_begin_evict(&registry, id) != EXPERT_RESIDENCY_BUSY ||
        expert_residency_begin_move(&registry, id, EXPERT_RESIDENCY_HOST_RAM,
                                    0) != EXPERT_RESIDENCY_BUSY)
        return fail("bound leases and protect an active GPU expert");
    copied = first;
    if (expert_residency_release(&registry, &first) != EXPERT_RESIDENCY_OK ||
        expert_residency_release(&registry, &copied) !=
            EXPERT_RESIDENCY_INVALID ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.in_flight_references != 0 ||
        snapshot.device_id != 7 ||
        snapshot.descriptor.byte_size != descriptor.byte_size ||
        snapshot.descriptor.quant_type != descriptor.quant_type ||
        snapshot.descriptor.eviction_priority != descriptor.eviction_priority)
        return fail("reject copied lease and preserve expert metadata");
    printf("expert=%llu:%u:%u state=%s tier=%s device=%llu bytes=%zu quant=%u priority=%u in_flight=%zu\n",
           (unsigned long long)snapshot.descriptor.id.model_id,
           snapshot.descriptor.id.layer_index,
           snapshot.descriptor.id.expert_index, state_name(snapshot.state),
           tier_name(snapshot.tier), (unsigned long long)snapshot.device_id,
           snapshot.descriptor.byte_size, snapshot.descriptor.quant_type,
           snapshot.descriptor.eviction_priority,
           snapshot.in_flight_references);
    if (expert_residency_begin_move(&registry, id, EXPERT_RESIDENCY_GPU_VRAM,
                                    7) != EXPERT_RESIDENCY_STATE ||
        expert_residency_begin_move(&registry, id, EXPERT_RESIDENCY_HOST_RAM,
                                    0) != EXPERT_RESIDENCY_OK ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_MOVING ||
        snapshot.tier != EXPERT_RESIDENCY_GPU_VRAM ||
        snapshot.target_tier != EXPERT_RESIDENCY_HOST_RAM ||
        expert_residency_acquire(&registry, id, &(expert_residency_lease){0}) !=
            EXPERT_RESIDENCY_STATE ||
        expert_residency_finish_move(&registry, id, 0) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_READY ||
        snapshot.tier != EXPERT_RESIDENCY_GPU_VRAM || snapshot.device_id != 7 ||
        expert_residency_begin_move(&registry, id, EXPERT_RESIDENCY_HOST_RAM,
                                    0) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_move(&registry, id, 1) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_begin_move(&registry, id, EXPERT_RESIDENCY_GPU_VRAM,
                                    0) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_move(&registry, id, 1) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.tier != EXPERT_RESIDENCY_GPU_VRAM || snapshot.device_id != 0 ||
        expert_residency_begin_evict(&registry, id) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_evict(&registry, id, 0) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_READY ||
        snapshot.tier != EXPERT_RESIDENCY_GPU_VRAM ||
        expert_residency_begin_evict(&registry, id) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_evict(&registry, id, 1) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_COLD ||
        snapshot.tier != EXPERT_RESIDENCY_COLD_FILE || snapshot.device_id)
        return fail("recover failed eviction and complete a later eviction");
    if (expert_residency_begin_load(&registry, id, EXPERT_RESIDENCY_HOST_RAM,
                                    0) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_load(&registry, id, 0) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_FAILED ||
        expert_residency_set_priority(&registry, id, 3) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.descriptor.eviction_priority != 3 ||
        expert_residency_begin_load(&registry, id, EXPERT_RESIDENCY_HOST_RAM,
                                    0) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_load(&registry, id, 1) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_BUSY)
        return fail("retry a failed load and refuse to drop resident metadata");
    if (expert_residency_begin_evict(&registry, id) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_evict(&registry, id, 1) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_OK ||
        registry.implementation)
        return fail("destroy only after expert returns to cold backing");
    return 0;
}

static int test_capacity_and_device_validation(void) {
    expert_residency_registry registry = {0};
    expert_residency_id first_id = {1, 0, 0};
    expert_residency_id second_id = {1, 0, 1};
    expert_residency_descriptor first = {first_id, 4096, 12, 0};
    expert_residency_descriptor second = {second_id, 8192, 24, 1};
    expert_residency_snapshot snapshot;
    if (expert_residency_init(&registry, 1, 1) != EXPERT_RESIDENCY_OK ||
        expert_residency_register(&registry, &first) != EXPERT_RESIDENCY_OK ||
        expert_residency_register(&registry, &second) !=
            EXPERT_RESIDENCY_CAPACITY ||
        expert_residency_begin_load(&registry, first_id,
                                    EXPERT_RESIDENCY_GPU_VRAM, 0) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_finish_load(&registry, first_id, 1) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_get_snapshot(&registry, first_id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.tier != EXPERT_RESIDENCY_GPU_VRAM || snapshot.device_id != 0 ||
        expert_residency_begin_evict(&registry, first_id) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_finish_evict(&registry, first_id, 1) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_begin_load(&registry, first_id,
                                    EXPERT_RESIDENCY_COLD_FILE, 1) !=
            EXPERT_RESIDENCY_INVALID ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_OK)
        return fail("enforce registry bounds and tier/device identity");
    return 0;
}

typedef struct {
    expert_residency_registry *registry;
    expert_residency_id id;
    int result;
} residency_thread_request;

static void *acquire_release_repeatedly(void *argument) {
    residency_thread_request *request = argument;
    unsigned int iteration;
    for (iteration = 0; iteration < 500; ++iteration) {
        expert_residency_lease lease = {0};
        if (expert_residency_acquire(request->registry, request->id, &lease) !=
                EXPERT_RESIDENCY_OK ||
            expert_residency_release(request->registry, &lease) !=
                EXPERT_RESIDENCY_OK) {
            request->result = 1;
            return NULL;
        }
    }
    return NULL;
}

static int test_concurrent_leases(void) {
    enum { THREAD_COUNT = 8 };
    expert_residency_registry registry = {0};
    expert_residency_id id = {23, 2, 5};
    expert_residency_descriptor descriptor = {id, 65536, 8, 2};
    expert_residency_snapshot snapshot;
    residency_thread_request requests[THREAD_COUNT];
    pthread_t threads[THREAD_COUNT];
    unsigned int i;
    if (expert_residency_init(&registry, 1, THREAD_COUNT) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_register(&registry, &descriptor) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_begin_load(&registry, id, EXPERT_RESIDENCY_HOST_RAM,
                                    0) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_load(&registry, id, 1) !=
            EXPERT_RESIDENCY_OK)
        return fail("initialize residency registry for concurrent lease use");
    for (i = 0; i < THREAD_COUNT; ++i) {
        requests[i] = (residency_thread_request){&registry, id, 0};
        if (pthread_create(&threads[i], NULL, acquire_release_repeatedly,
                           &requests[i]) != 0)
            return fail("create concurrent residency caller");
    }
    for (i = 0; i < THREAD_COUNT; ++i) {
        if (pthread_join(threads[i], NULL) != 0 || requests[i].result)
            return fail("join concurrent residency caller");
    }
    if (expert_residency_get_snapshot(&registry, id, &snapshot) !=
            EXPERT_RESIDENCY_OK ||
        snapshot.in_flight_references ||
        expert_residency_begin_evict(&registry, id) != EXPERT_RESIDENCY_OK ||
        expert_residency_finish_evict(&registry, id, 1) !=
            EXPERT_RESIDENCY_OK ||
        expert_residency_destroy(&registry) != EXPERT_RESIDENCY_OK)
        return fail("balance concurrent references before eviction");
    return 0;
}

int main(void) {
    if (test_lifecycle_and_diagnostic() || test_capacity_and_device_validation() ||
        test_concurrent_leases())
        return 1;
    puts("Expert residency metadata state machine: PASS");
    return 0;
}
