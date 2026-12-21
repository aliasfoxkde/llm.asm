#include "runtime_expert_seam.h"

#include <stdlib.h>
#include <string.h>

#define SEAM_MAX_LEASES 256

typedef struct {
    runtime_expert_seam_lease leases[SEAM_MAX_LEASES];
    size_t lease_count;
    uint64_t next_lease_id;
    uint64_t device_id;
    int fault_injected;
    runtime_expert_seam_stats stats;
    expert_residency_registry residency;
    hot_row_cache cache;
    hot_row_cache_backend backend;
    size_t row_bytes;
} seam_impl;

static seam_impl *get_impl(runtime_expert_seam *seam) {
    return (seam_impl *)seam->implementation;
}

runtime_expert_seam_result runtime_expert_seam_init(
    runtime_expert_seam *seam,
    const runtime_expert_seam_config *config,
    const hot_row_cache_backend *backend,
    uint64_t device_id) {
    if (!seam || !config || !backend) return RUNTIME_EXPERT_SEAM_INVALID;
    if (config->expert_capacity == 0 || config->lease_capacity == 0 ||
        config->slot_count == 0 || config->row_bytes == 0)
        return RUNTIME_EXPERT_SEAM_INVALID;
    if (config->lease_capacity > SEAM_MAX_LEASES)
        return RUNTIME_EXPERT_SEAM_CAPACITY;

    seam_impl *impl = calloc(1, sizeof(seam_impl));
    if (!impl) return RUNTIME_EXPERT_SEAM_INVALID;

    impl->device_id = device_id;
    impl->backend = *backend;
    impl->row_bytes = config->row_bytes;
    impl->next_lease_id = 1;

    expert_residency_result res = expert_residency_init(
        &impl->residency, config->expert_capacity, config->lease_capacity);
    if (res != EXPERT_RESIDENCY_OK) {
        free(impl);
        return RUNTIME_EXPERT_SEAM_INVALID;
    }

    hot_row_cache_result cache_res = hot_row_cache_init(
        &impl->cache, &impl->backend, device_id,
        config->slot_count, config->lease_capacity,
        config->row_bytes, config->policy);
    if (cache_res != HOT_ROW_CACHE_OK) {
        expert_residency_destroy(&impl->residency);
        free(impl);
        return RUNTIME_EXPERT_SEAM_INVALID;
    }

    seam->implementation = impl;
    return RUNTIME_EXPERT_SEAM_OK;
}

runtime_expert_seam_result runtime_expert_seam_register_expert(
    runtime_expert_seam *seam,
    const expert_residency_descriptor *descriptor) {
    if (!seam || !descriptor) return RUNTIME_EXPERT_SEAM_INVALID;
    seam_impl *impl = get_impl(seam);
    expert_residency_result res = expert_residency_register(
        &impl->residency, descriptor);
    return res == EXPERT_RESIDENCY_OK ? RUNTIME_EXPERT_SEAM_OK
                                      : RUNTIME_EXPERT_SEAM_STATE;
}

runtime_expert_seam_result runtime_expert_seam_begin_load(
    runtime_expert_seam *seam,
    expert_residency_id expert_id,
    expert_residency_tier target_tier,
    uint64_t target_device_id) {
    if (!seam) return RUNTIME_EXPERT_SEAM_INVALID;
    seam_impl *impl = get_impl(seam);
    expert_residency_result res = expert_residency_begin_load(
        &impl->residency, expert_id, target_tier, target_device_id);
    return res == EXPERT_RESIDENCY_OK ? RUNTIME_EXPERT_SEAM_OK
                                      : RUNTIME_EXPERT_SEAM_STATE;
}

runtime_expert_seam_result runtime_expert_seam_finish_load(
    runtime_expert_seam *seam,
    expert_residency_id expert_id,
    int success) {
    if (!seam) return RUNTIME_EXPERT_SEAM_INVALID;
    seam_impl *impl = get_impl(seam);
    expert_residency_result res = expert_residency_finish_load(
        &impl->residency, expert_id, success);
    return res == EXPERT_RESIDENCY_OK ? RUNTIME_EXPERT_SEAM_OK
                                      : RUNTIME_EXPERT_SEAM_STATE;
}

runtime_expert_seam_result runtime_expert_seam_lookup(
    runtime_expert_seam *seam,
    expert_residency_id expert_id,
    uint64_t row_key,
    uint64_t row_version,
    const void *row_data,
    runtime_expert_seam_lease *lease) {
    if (!seam || !lease || !row_data) return RUNTIME_EXPERT_SEAM_INVALID;
    seam_impl *impl = get_impl(seam);

    /* Fault injection: fail all lookups after fault is injected. */
    if (impl->fault_injected) {
        impl->stats.faults++;
        return RUNTIME_EXPERT_SEAM_FAULT;
    }

    /* Check capacity. */
    if (impl->lease_count >= SEAM_MAX_LEASES)
        return RUNTIME_EXPERT_SEAM_CAPACITY;

    impl->stats.lookups++;

    /* Acquire residency lease. */
    expert_residency_lease res_lease = {0};
    expert_residency_result res = expert_residency_acquire(
        &impl->residency, expert_id, &res_lease);
    if (res != EXPERT_RESIDENCY_OK)
        return RUNTIME_EXPERT_SEAM_STATE;

    /* Acquire cache lease. */
    hot_row_cache_lease cache_lease = {0};
    int cache_hit = 0;
    hot_row_cache_result cache_res = hot_row_cache_acquire(
        &impl->cache, row_key, row_version, row_data,
        impl->row_bytes, &cache_lease, &cache_hit);
    if (cache_res != HOT_ROW_CACHE_OK) {
        /* Roll back residency lease. */
        expert_residency_release(&impl->residency, &res_lease);
        impl->stats.misses++;
        return RUNTIME_EXPERT_SEAM_BACKEND;
    }

    /* Record the seam lease. */
    size_t idx = impl->lease_count++;
    impl->leases[idx].expert_id = expert_id;
    impl->leases[idx].row_key = row_key;
    impl->leases[idx].row_version = row_version;
    impl->leases[idx].seam_lease_id = impl->next_lease_id++;
    impl->leases[idx].residency = res_lease;
    impl->leases[idx].cache = cache_lease;
    impl->leases[idx].cache_hit = cache_hit;
    impl->leases[idx].cancelled = 0;

    *lease = impl->leases[idx];
    impl->stats.active_leases = impl->lease_count;
    if (cache_hit) impl->stats.hits++;
    else impl->stats.misses++;

    return RUNTIME_EXPERT_SEAM_OK;
}

runtime_expert_seam_result runtime_expert_seam_release(
    runtime_expert_seam *seam,
    runtime_expert_seam_lease *lease) {
    if (!seam || !lease) return RUNTIME_EXPERT_SEAM_INVALID;
    seam_impl *impl = get_impl(seam);

    /* Find the lease in the internal array. */
    size_t found = SIZE_MAX;
    for (size_t i = 0; i < impl->lease_count; i++) {
        if (impl->leases[i].seam_lease_id == lease->seam_lease_id) {
            found = i;
            break;
        }
    }
    if (found == SIZE_MAX) return RUNTIME_EXPERT_SEAM_STATE;

    /* Release cache lease if not already cancelled. */
    if (!impl->leases[found].cancelled) {
        hot_row_cache_release(&impl->cache, &impl->leases[found].cache);
    }

    /* Release residency lease. */
    expert_residency_release(&impl->residency, &impl->leases[found].residency);

    /* Remove from array (swap with last). */
    impl->lease_count--;
    if (found < impl->lease_count) {
        impl->leases[found] = impl->leases[impl->lease_count];
    }
    impl->stats.active_leases = impl->lease_count;

    return RUNTIME_EXPERT_SEAM_OK;
}

runtime_expert_seam_result runtime_expert_seam_cancel(
    runtime_expert_seam *seam,
    uint64_t seam_lease_id) {
    if (!seam) return RUNTIME_EXPERT_SEAM_INVALID;
    seam_impl *impl = get_impl(seam);

    for (size_t i = 0; i < impl->lease_count; i++) {
        if (impl->leases[i].seam_lease_id == seam_lease_id) {
            /* Release cache lease immediately. */
            if (!impl->leases[i].cancelled) {
                hot_row_cache_release(&impl->cache, &impl->leases[i].cache);
                impl->leases[i].cancelled = 1;
                impl->stats.cancellations++;
            }
            return RUNTIME_EXPERT_SEAM_OK;
        }
    }
    return RUNTIME_EXPERT_SEAM_STATE;
}

runtime_expert_seam_result runtime_expert_seam_inject_fault(
    runtime_expert_seam *seam,
    size_t *rolled_back) {
    if (!seam) return RUNTIME_EXPERT_SEAM_INVALID;
    seam_impl *impl = get_impl(seam);

    impl->fault_injected = 1;
    size_t count = 0;

    /* Roll back all in-flight leases. */
    for (size_t i = 0; i < impl->lease_count; i++) {
        if (!impl->leases[i].cancelled) {
            hot_row_cache_release(&impl->cache, &impl->leases[i].cache);
            impl->leases[i].cancelled = 1;
        }
        expert_residency_release(&impl->residency, &impl->leases[i].residency);
        count++;
    }

    /* Clear all leases. */
    impl->lease_count = 0;
    impl->stats.active_leases = 0;
    impl->stats.faults++;
    impl->stats.rollbacks += count;

    if (rolled_back) *rolled_back = count;
    return RUNTIME_EXPERT_SEAM_OK;
}

runtime_expert_seam_result runtime_expert_seam_get_stats(
    runtime_expert_seam *seam,
    runtime_expert_seam_stats *stats) {
    if (!seam || !stats) return RUNTIME_EXPERT_SEAM_INVALID;
    *stats = get_impl(seam)->stats;
    return RUNTIME_EXPERT_SEAM_OK;
}

runtime_expert_seam_result runtime_expert_seam_destroy(
    runtime_expert_seam *seam) {
    if (!seam) return RUNTIME_EXPERT_SEAM_INVALID;
    seam_impl *impl = get_impl(seam);

    /* Refuse if any leases are in-flight. */
    if (impl->lease_count > 0)
        return RUNTIME_EXPERT_SEAM_BUSY;

    hot_row_cache_destroy(&impl->cache);
    expert_residency_destroy(&impl->residency);
    free(impl);
    seam->implementation = NULL;
    return RUNTIME_EXPERT_SEAM_OK;
}
