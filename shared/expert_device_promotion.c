#include "expert_device_promotion.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    DEVICE_SLOT_EMPTY = 0,
    DEVICE_SLOT_PROMOTING = 1,
    DEVICE_SLOT_READY = 2,
    DEVICE_SLOT_EVICTING = 3
} device_slot_state;

typedef struct {
    expert_residency_id id;
    uint64_t address;
    size_t byte_count;
    device_slot_state state;
} device_slot;

typedef struct {
    expert_residency_registry *registry;
    expert_host_stager *host_stager;
    expert_device_promotion_backend backend;
    uint64_t device_id;
    device_slot *slots;
    size_t slot_capacity;
    size_t byte_capacity;
    size_t bytes_reserved;
    size_t peak_bytes_reserved;
    uint64_t successful_promotions;
    uint64_t evictions;
    atomic_bool locked;
} promoter_impl;

static void lock_promoter(promoter_impl *impl) {
    while (atomic_exchange_explicit(&impl->locked, 1, memory_order_acquire)) {
    }
}

static void unlock_promoter(promoter_impl *impl) {
    atomic_store_explicit(&impl->locked, 0, memory_order_release);
}

static int same_id(expert_residency_id a, expert_residency_id b) {
    return a.model_id == b.model_id && a.layer_index == b.layer_index &&
           a.expert_index == b.expert_index;
}

static size_t find_slot(const promoter_impl *impl, expert_residency_id id) {
    size_t i;
    for (i = 0; i < impl->slot_capacity; ++i) {
        if (impl->slots[i].state != DEVICE_SLOT_EMPTY &&
            same_id(impl->slots[i].id, id))
            return i;
    }
    return SIZE_MAX;
}

static size_t find_empty(const promoter_impl *impl) {
    size_t i;
    for (i = 0; i < impl->slot_capacity; ++i)
        if (impl->slots[i].state == DEVICE_SLOT_EMPTY) return i;
    return SIZE_MAX;
}

static expert_device_promotion_result host_result(
    expert_host_staging_result result) {
    if (result == EXPERT_HOST_STAGING_INVALID)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    if (result == EXPERT_HOST_STAGING_BUSY ||
        result == EXPERT_HOST_STAGING_CAPACITY)
        return EXPERT_DEVICE_PROMOTION_BUSY;
    if (result == EXPERT_HOST_STAGING_RESIDENCY)
        return EXPERT_DEVICE_PROMOTION_RESIDENCY;
    if (result != EXPERT_HOST_STAGING_OK)
        return EXPERT_DEVICE_PROMOTION_BACKEND;
    return EXPERT_DEVICE_PROMOTION_OK;
}

static expert_device_promotion_result residency_result(
    expert_residency_result result) {
    if (result == EXPERT_RESIDENCY_INVALID)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    if (result == EXPERT_RESIDENCY_BUSY ||
        result == EXPERT_RESIDENCY_CAPACITY)
        return EXPERT_DEVICE_PROMOTION_BUSY;
    if (result != EXPERT_RESIDENCY_OK)
        return EXPERT_DEVICE_PROMOTION_RESIDENCY;
    return EXPERT_DEVICE_PROMOTION_OK;
}

expert_device_promotion_result expert_device_promoter_init(
    expert_device_promoter *promoter, expert_residency_registry *registry,
    expert_host_stager *host_stager, uint64_t device_id,
    size_t slot_capacity, size_t byte_capacity,
    const expert_device_promotion_backend *backend) {
    promoter_impl *impl;
    if (!promoter || promoter->implementation || !registry ||
        !registry->implementation || !host_stager ||
        !host_stager->implementation || !slot_capacity || !byte_capacity ||
        slot_capacity > SIZE_MAX / sizeof(device_slot) || !backend ||
        !backend->allocate || !backend->copy_from_host ||
        !backend->synchronize || !backend->release)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    impl = calloc(1, sizeof(*impl));
    if (!impl) return EXPERT_DEVICE_PROMOTION_BACKEND;
    impl->slots = calloc(slot_capacity, sizeof(*impl->slots));
    if (!impl->slots) {
        free(impl);
        return EXPERT_DEVICE_PROMOTION_BACKEND;
    }
    impl->registry = registry;
    impl->host_stager = host_stager;
    impl->backend = *backend;
    impl->device_id = device_id;
    impl->slot_capacity = slot_capacity;
    impl->byte_capacity = byte_capacity;
    atomic_init(&impl->locked, 0);
    promoter->implementation = impl;
    return EXPERT_DEVICE_PROMOTION_OK;
}

expert_device_promotion_result expert_device_promoter_promote(
    expert_device_promoter *promoter, expert_residency_id id) {
    promoter_impl *impl;
    expert_residency_snapshot snapshot;
    expert_host_staging_lease source = {0};
    expert_host_staging_result host_status;
    expert_residency_result resident_status;
    size_t index;
    uint64_t address = 0;
    size_t byte_count;
    int allocated = 0;
    int copy_succeeded;
    int synchronization_succeeded;
    if (!promoter || !promoter->implementation || !id.model_id)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    impl = promoter->implementation;
    resident_status = expert_residency_get_snapshot(impl->registry, id,
                                                      &snapshot);
    if (resident_status != EXPERT_RESIDENCY_OK)
        return residency_result(resident_status);
    byte_count = snapshot.descriptor.byte_size;
    if (!byte_count || byte_count > impl->byte_capacity)
        return EXPERT_DEVICE_PROMOTION_CAPACITY;
    lock_promoter(impl);
    if (find_slot(impl, id) != SIZE_MAX) {
        unlock_promoter(impl);
        return EXPERT_DEVICE_PROMOTION_INVALID;
    }
    index = find_empty(impl);
    if (index == SIZE_MAX) {
        unlock_promoter(impl);
        return EXPERT_DEVICE_PROMOTION_CAPACITY;
    }
    if (byte_count > impl->byte_capacity - impl->bytes_reserved) {
        unlock_promoter(impl);
        return EXPERT_DEVICE_PROMOTION_CAPACITY;
    }
    impl->slots[index].id = id;
    impl->slots[index].byte_count = byte_count;
    impl->slots[index].state = DEVICE_SLOT_PROMOTING;
    impl->bytes_reserved += byte_count;
    if (impl->bytes_reserved > impl->peak_bytes_reserved)
        impl->peak_bytes_reserved = impl->bytes_reserved;
    unlock_promoter(impl);

    host_status = expert_host_stager_acquire(impl->host_stager, id, &source);
    if (host_status != EXPERT_HOST_STAGING_OK) goto promotion_failure;
    if (source.byte_count != byte_count) {
        host_status = EXPERT_HOST_STAGING_INVALID;
        goto promotion_failure;
    }
    if (!impl->backend.allocate(impl->backend.context, byte_count, &address)) {
        host_status = expert_host_stager_release(impl->host_stager, &source);
        goto promotion_failure;
    }
    allocated = 1;
    copy_succeeded = impl->backend.copy_from_host(
        impl->backend.context, address, source.bytes, byte_count);
    synchronization_succeeded =
        impl->backend.synchronize(impl->backend.context);
    if (!copy_succeeded || !synchronization_succeeded) {
        host_status = expert_host_stager_release(impl->host_stager, &source);
        goto promotion_failure;
    }
    host_status = expert_host_stager_release(impl->host_stager, &source);
    if (host_status != EXPERT_HOST_STAGING_OK) goto promotion_failure;

    resident_status = expert_residency_begin_move(
        impl->registry, id, EXPERT_RESIDENCY_GPU_VRAM, impl->device_id);
    if (resident_status != EXPERT_RESIDENCY_OK) {
        host_status = EXPERT_HOST_STAGING_RESIDENCY;
        goto promotion_failure;
    }
    resident_status = expert_residency_finish_move(impl->registry, id, 1);
    if (resident_status != EXPERT_RESIDENCY_OK ||
        expert_host_stager_mark_replica(impl->host_stager, id,
                                        impl->device_id) !=
            EXPERT_HOST_STAGING_OK) {
        (void)expert_residency_begin_move(impl->registry, id,
                                         EXPERT_RESIDENCY_HOST_RAM, 0);
        (void)expert_residency_finish_move(impl->registry, id, 1);
        host_status = EXPERT_HOST_STAGING_RESIDENCY;
        goto promotion_failure;
    }
    lock_promoter(impl);
    impl->slots[index].address = address;
    impl->slots[index].state = DEVICE_SLOT_READY;
    if (impl->successful_promotions != UINT64_MAX)
        ++impl->successful_promotions;
    unlock_promoter(impl);
    return EXPERT_DEVICE_PROMOTION_OK;

promotion_failure:
    if (source.residency.lease_id)
        (void)expert_host_stager_release(impl->host_stager, &source);
    if (allocated)
        impl->backend.release(impl->backend.context, address, byte_count);
    lock_promoter(impl);
    memset(&impl->slots[index], 0, sizeof(impl->slots[index]));
    impl->bytes_reserved -= byte_count;
    unlock_promoter(impl);
    return host_status == EXPERT_HOST_STAGING_OK
               ? EXPERT_DEVICE_PROMOTION_BACKEND
               : host_result(host_status);
}

expert_device_promotion_result expert_device_promoter_acquire(
    expert_device_promoter *promoter, expert_residency_id id,
    expert_device_lease *lease) {
    promoter_impl *impl;
    expert_residency_result result;
    size_t index;
    if (!promoter || !promoter->implementation || !id.model_id || !lease ||
        lease->residency.lease_id || lease->byte_count)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    impl = promoter->implementation;
    lock_promoter(impl);
    index = find_slot(impl, id);
    if (index == SIZE_MAX ||
        impl->slots[index].state != DEVICE_SLOT_READY) {
        unlock_promoter(impl);
        return EXPERT_DEVICE_PROMOTION_RESIDENCY;
    }
    result = expert_residency_acquire(impl->registry, id, &lease->residency);
    if (result != EXPERT_RESIDENCY_OK) {
        unlock_promoter(impl);
        return residency_result(result);
    }
    lease->device_address = impl->slots[index].address;
    lease->byte_count = impl->slots[index].byte_count;
    unlock_promoter(impl);
    return EXPERT_DEVICE_PROMOTION_OK;
}

expert_device_promotion_result expert_device_promoter_release(
    expert_device_promoter *promoter, expert_device_lease *lease) {
    promoter_impl *impl;
    expert_residency_result result;
    if (!promoter || !promoter->implementation || !lease ||
        !lease->residency.lease_id || !lease->byte_count)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    impl = promoter->implementation;
    lock_promoter(impl);
    result = expert_residency_release(impl->registry, &lease->residency);
    if (result != EXPERT_RESIDENCY_OK) {
        unlock_promoter(impl);
        return residency_result(result);
    }
    memset(lease, 0, sizeof(*lease));
    unlock_promoter(impl);
    return EXPERT_DEVICE_PROMOTION_OK;
}

expert_device_promotion_result expert_device_promoter_evict(
    expert_device_promoter *promoter, expert_residency_id id) {
    promoter_impl *impl;
    expert_residency_result resident_status;
    expert_host_staging_result host_status;
    size_t index;
    uint64_t address;
    size_t byte_count;
    if (!promoter || !promoter->implementation || !id.model_id)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    impl = promoter->implementation;
    lock_promoter(impl);
    index = find_slot(impl, id);
    if (index == SIZE_MAX ||
        impl->slots[index].state != DEVICE_SLOT_READY) {
        unlock_promoter(impl);
        return EXPERT_DEVICE_PROMOTION_RESIDENCY;
    }
    impl->slots[index].state = DEVICE_SLOT_EVICTING;
    address = impl->slots[index].address;
    byte_count = impl->slots[index].byte_count;
    unlock_promoter(impl);

    resident_status = expert_residency_begin_evict(impl->registry, id);
    if (resident_status != EXPERT_RESIDENCY_OK) {
        lock_promoter(impl);
        impl->slots[index].state = DEVICE_SLOT_READY;
        unlock_promoter(impl);
        return residency_result(resident_status);
    }
    host_status = expert_host_stager_discard_replica(impl->host_stager, id);
    if (host_status != EXPERT_HOST_STAGING_OK) {
        (void)expert_residency_finish_evict(impl->registry, id, 0);
        lock_promoter(impl);
        impl->slots[index].state = DEVICE_SLOT_READY;
        unlock_promoter(impl);
        return host_result(host_status);
    }
    impl->backend.release(impl->backend.context, address, byte_count);
    resident_status = expert_residency_finish_evict(impl->registry, id, 1);
    if (resident_status != EXPERT_RESIDENCY_OK)
        return EXPERT_DEVICE_PROMOTION_RESIDENCY;
    lock_promoter(impl);
    memset(&impl->slots[index], 0, sizeof(impl->slots[index]));
    impl->bytes_reserved -= byte_count;
    if (impl->evictions != UINT64_MAX) ++impl->evictions;
    unlock_promoter(impl);
    return EXPERT_DEVICE_PROMOTION_OK;
}

expert_device_promotion_result expert_device_promoter_get_stats(
    expert_device_promoter *promoter, expert_device_promotion_stats *stats) {
    promoter_impl *impl;
    size_t i;
    if (!promoter || !promoter->implementation || !stats)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    impl = promoter->implementation;
    lock_promoter(impl);
    memset(stats, 0, sizeof(*stats));
    stats->slot_capacity = impl->slot_capacity;
    stats->byte_capacity = impl->byte_capacity;
    stats->bytes_reserved = impl->bytes_reserved;
    stats->peak_bytes_reserved = impl->peak_bytes_reserved;
    stats->successful_promotions = impl->successful_promotions;
    stats->evictions = impl->evictions;
    for (i = 0; i < impl->slot_capacity; ++i) {
        expert_residency_snapshot snapshot;
        if (impl->slots[i].state == DEVICE_SLOT_READY) ++stats->resident_slots;
        if (impl->slots[i].state != DEVICE_SLOT_EMPTY &&
            expert_residency_get_snapshot(impl->registry,
                                          impl->slots[i].id, &snapshot) ==
                EXPERT_RESIDENCY_OK) {
            if (snapshot.in_flight_references >
                SIZE_MAX - stats->in_flight_references)
                stats->in_flight_references = SIZE_MAX;
            else
                stats->in_flight_references +=
                    snapshot.in_flight_references;
        }
    }
    unlock_promoter(impl);
    return EXPERT_DEVICE_PROMOTION_OK;
}

expert_device_promotion_result expert_device_promoter_destroy(
    expert_device_promoter *promoter) {
    promoter_impl *impl;
    size_t i;
    if (!promoter || !promoter->implementation)
        return EXPERT_DEVICE_PROMOTION_INVALID;
    impl = promoter->implementation;
    lock_promoter(impl);
    for (i = 0; i < impl->slot_capacity; ++i) {
        if (impl->slots[i].state != DEVICE_SLOT_EMPTY) {
            unlock_promoter(impl);
            return EXPERT_DEVICE_PROMOTION_BUSY;
        }
    }
    promoter->implementation = NULL;
    unlock_promoter(impl);
    free(impl->slots);
    free(impl);
    return EXPERT_DEVICE_PROMOTION_OK;
}
