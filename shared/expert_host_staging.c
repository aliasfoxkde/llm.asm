#include "expert_host_staging.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    HOST_SLOT_EMPTY = 0,
    HOST_SLOT_LOADING = 1,
    HOST_SLOT_READY = 2,
    HOST_SLOT_EVICTING = 3,
    HOST_SLOT_REPLICA = 4
} host_slot_state;

typedef struct {
    expert_residency_id id;
    void *allocation;
    size_t byte_count;
    host_slot_state state;
} expert_host_slot;

typedef struct {
    expert_residency_registry *registry;
    expert_host_staging_allocator allocator;
    expert_host_slot *slots;
    size_t slot_capacity;
    size_t byte_capacity;
    size_t bytes_reserved;
    size_t peak_bytes_reserved;
    uint64_t successful_loads;
    uint64_t allocation_failures;
    uint64_t evictions;
    atomic_bool locked;
} expert_host_stager_impl;

static void lock_stager(expert_host_stager_impl *impl) {
    while (atomic_exchange_explicit(&impl->locked, 1, memory_order_acquire)) {
    }
}

static void unlock_stager(expert_host_stager_impl *impl) {
    atomic_store_explicit(&impl->locked, 0, memory_order_release);
}

static void *default_allocate(void *context, size_t byte_count) {
    (void)context;
    return malloc(byte_count);
}

static void default_release(void *context, void *allocation,
                            size_t byte_count) {
    (void)context;
    (void)byte_count;
    free(allocation);
}

static int id_equal(expert_residency_id left, expert_residency_id right) {
    return left.model_id == right.model_id &&
           left.layer_index == right.layer_index &&
           left.expert_index == right.expert_index;
}

static size_t find_slot(const expert_host_stager_impl *impl,
                        expert_residency_id id) {
    size_t i;
    for (i = 0; i < impl->slot_capacity; ++i) {
        if (impl->slots[i].state != HOST_SLOT_EMPTY &&
            id_equal(impl->slots[i].id, id))
            return i;
    }
    return SIZE_MAX;
}

static size_t find_empty_slot(const expert_host_stager_impl *impl) {
    size_t i;
    for (i = 0; i < impl->slot_capacity; ++i) {
        if (impl->slots[i].state == HOST_SLOT_EMPTY) return i;
    }
    return SIZE_MAX;
}

static expert_host_staging_result map_residency_result(
    expert_residency_result result) {
    if (result == EXPERT_RESIDENCY_INVALID)
        return EXPERT_HOST_STAGING_INVALID;
    if (result == EXPERT_RESIDENCY_BUSY) return EXPERT_HOST_STAGING_BUSY;
    if (result == EXPERT_RESIDENCY_CAPACITY)
        return EXPERT_HOST_STAGING_CAPACITY;
    if (result == EXPERT_RESIDENCY_OVERFLOW)
        return EXPERT_HOST_STAGING_OVERFLOW;
    if (result != EXPERT_RESIDENCY_OK) return EXPERT_HOST_STAGING_RESIDENCY;
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_init(
    expert_host_stager *stager, expert_residency_registry *registry,
    size_t slot_capacity, size_t byte_capacity,
    const expert_host_staging_allocator *allocator) {
    expert_host_stager_impl *impl;
    if (!stager || stager->implementation || !registry ||
        !registry->implementation || !slot_capacity || !byte_capacity ||
        slot_capacity > SIZE_MAX / sizeof(expert_host_slot) ||
        (allocator && (!allocator->allocate || !allocator->release)))
        return EXPERT_HOST_STAGING_INVALID;
    impl = calloc(1, sizeof(*impl));
    if (!impl) return EXPERT_HOST_STAGING_BACKEND;
    impl->slots = calloc(slot_capacity, sizeof(*impl->slots));
    if (!impl->slots) {
        free(impl);
        return EXPERT_HOST_STAGING_BACKEND;
    }
    impl->registry = registry;
    impl->slot_capacity = slot_capacity;
    impl->byte_capacity = byte_capacity;
    impl->allocator = allocator ? *allocator
                                : (expert_host_staging_allocator){
                                      NULL, default_allocate, default_release};
    atomic_init(&impl->locked, 0);
    stager->implementation = impl;
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_stage(
    expert_host_stager *stager, expert_residency_id id,
    const void *source_mapping, size_t source_size, size_t source_offset,
    size_t byte_count) {
    expert_host_stager_impl *impl;
    expert_host_slot *slot;
    size_t index;
    void *allocation;
    expert_residency_result residency_result;
    expert_residency_snapshot snapshot;
    if (!stager || !stager->implementation || !id.model_id ||
        !source_mapping || !byte_count || source_offset > source_size ||
        byte_count > source_size - source_offset)
        return EXPERT_HOST_STAGING_INVALID;
    impl = stager->implementation;
    lock_stager(impl);
    if (find_slot(impl, id) != SIZE_MAX) {
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_INVALID;
    }
    index = find_empty_slot(impl);
    if (index == SIZE_MAX || byte_count > impl->byte_capacity -
                                               impl->bytes_reserved) {
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_CAPACITY;
    }
    residency_result = expert_residency_get_snapshot(impl->registry, id,
                                                      &snapshot);
    if (residency_result != EXPERT_RESIDENCY_OK ||
        snapshot.descriptor.byte_size != byte_count) {
        unlock_stager(impl);
        return residency_result == EXPERT_RESIDENCY_OK
                   ? EXPERT_HOST_STAGING_INVALID
                   : map_residency_result(residency_result);
    }
    residency_result = expert_residency_begin_load(
        impl->registry, id, EXPERT_RESIDENCY_HOST_RAM, 0);
    if (residency_result != EXPERT_RESIDENCY_OK) {
        unlock_stager(impl);
        return map_residency_result(residency_result);
    }
    slot = &impl->slots[index];
    slot->id = id;
    slot->byte_count = byte_count;
    slot->state = HOST_SLOT_LOADING;
    impl->bytes_reserved += byte_count;
    if (impl->bytes_reserved > impl->peak_bytes_reserved)
        impl->peak_bytes_reserved = impl->bytes_reserved;
    unlock_stager(impl);

    allocation = impl->allocator.allocate(impl->allocator.context, byte_count);
    if (!allocation) {
        lock_stager(impl);
        (void)expert_residency_finish_load(impl->registry, id, 0);
        memset(slot, 0, sizeof(*slot));
        impl->bytes_reserved -= byte_count;
        if (impl->allocation_failures != UINT64_MAX)
            ++impl->allocation_failures;
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_BACKEND;
    }
    memcpy(allocation, (const unsigned char *)source_mapping + source_offset,
           byte_count);

    lock_stager(impl);
    residency_result = expert_residency_finish_load(impl->registry, id, 1);
    if (residency_result != EXPERT_RESIDENCY_OK) {
        impl->allocator.release(impl->allocator.context, allocation,
                                byte_count);
        memset(slot, 0, sizeof(*slot));
        impl->bytes_reserved -= byte_count;
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_RESIDENCY;
    }
    slot->allocation = allocation;
    slot->state = HOST_SLOT_READY;
    if (impl->successful_loads != UINT64_MAX) ++impl->successful_loads;
    unlock_stager(impl);
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_acquire(
    expert_host_stager *stager, expert_residency_id id,
    expert_host_staging_lease *lease) {
    expert_host_stager_impl *impl;
    expert_residency_snapshot snapshot;
    size_t index;
    expert_residency_result result;
    if (!stager || !stager->implementation || !id.model_id || !lease ||
        lease->residency.lease_id || lease->bytes || lease->byte_count)
        return EXPERT_HOST_STAGING_INVALID;
    impl = stager->implementation;
    lock_stager(impl);
    index = find_slot(impl, id);
    if (index == SIZE_MAX || impl->slots[index].state != HOST_SLOT_READY) {
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_RESIDENCY;
    }
    result = expert_residency_get_snapshot(impl->registry, id, &snapshot);
    if (result != EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_READY ||
        snapshot.tier != EXPERT_RESIDENCY_HOST_RAM ||
        snapshot.descriptor.byte_size != impl->slots[index].byte_count) {
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_RESIDENCY;
    }
    result = expert_residency_acquire(impl->registry, id, &lease->residency);
    if (result != EXPERT_RESIDENCY_OK) {
        unlock_stager(impl);
        return map_residency_result(result);
    }
    lease->bytes = impl->slots[index].allocation;
    lease->byte_count = impl->slots[index].byte_count;
    unlock_stager(impl);
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_release(
    expert_host_stager *stager, expert_host_staging_lease *lease) {
    expert_host_stager_impl *impl;
    expert_residency_result result;
    if (!stager || !stager->implementation || !lease || !lease->bytes ||
        !lease->residency.lease_id)
        return EXPERT_HOST_STAGING_INVALID;
    impl = stager->implementation;
    lock_stager(impl);
    result = expert_residency_release(impl->registry, &lease->residency);
    if (result != EXPERT_RESIDENCY_OK) {
        unlock_stager(impl);
        return map_residency_result(result);
    }
    memset(lease, 0, sizeof(*lease));
    unlock_stager(impl);
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_evict(
    expert_host_stager *stager, expert_residency_id id) {
    expert_host_stager_impl *impl;
    expert_host_slot *slot;
    size_t index;
    void *allocation;
    size_t byte_count;
    expert_residency_result result;
    if (!stager || !stager->implementation || !id.model_id)
        return EXPERT_HOST_STAGING_INVALID;
    impl = stager->implementation;
    lock_stager(impl);
    index = find_slot(impl, id);
    if (index == SIZE_MAX || impl->slots[index].state != HOST_SLOT_READY) {
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_RESIDENCY;
    }
    result = expert_residency_begin_evict(impl->registry, id);
    if (result != EXPERT_RESIDENCY_OK) {
        unlock_stager(impl);
        return map_residency_result(result);
    }
    slot = &impl->slots[index];
    slot->state = HOST_SLOT_EVICTING;
    allocation = slot->allocation;
    byte_count = slot->byte_count;
    unlock_stager(impl);

    impl->allocator.release(impl->allocator.context, allocation, byte_count);

    lock_stager(impl);
    result = expert_residency_finish_evict(impl->registry, id, 1);
    if (result != EXPERT_RESIDENCY_OK) {
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_RESIDENCY;
    }
    memset(slot, 0, sizeof(*slot));
    impl->bytes_reserved -= byte_count;
    if (impl->evictions != UINT64_MAX) ++impl->evictions;
    unlock_stager(impl);
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_mark_replica(
    expert_host_stager *stager, expert_residency_id id, uint64_t device_id) {
    expert_host_stager_impl *impl;
    expert_residency_snapshot snapshot;
    size_t index;
    expert_residency_result result;
    if (!stager || !stager->implementation || !id.model_id)
        return EXPERT_HOST_STAGING_INVALID;
    impl = stager->implementation;
    lock_stager(impl);
    index = find_slot(impl, id);
    if (index == SIZE_MAX || impl->slots[index].state != HOST_SLOT_READY) {
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_RESIDENCY;
    }
    result = expert_residency_get_snapshot(impl->registry, id, &snapshot);
    if (result != EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_READY ||
        snapshot.tier != EXPERT_RESIDENCY_GPU_VRAM ||
        snapshot.device_id != device_id) {
        unlock_stager(impl);
        return result == EXPERT_RESIDENCY_OK
                   ? EXPERT_HOST_STAGING_BUSY
                   : map_residency_result(result);
    }
    impl->slots[index].state = HOST_SLOT_REPLICA;
    unlock_stager(impl);
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_discard_replica(
    expert_host_stager *stager, expert_residency_id id) {
    expert_host_stager_impl *impl;
    expert_host_slot *slot;
    expert_residency_snapshot snapshot;
    size_t index;
    void *allocation;
    size_t byte_count;
    expert_residency_result result;
    if (!stager || !stager->implementation || !id.model_id)
        return EXPERT_HOST_STAGING_INVALID;
    impl = stager->implementation;
    lock_stager(impl);
    index = find_slot(impl, id);
    if (index == SIZE_MAX || impl->slots[index].state != HOST_SLOT_REPLICA) {
        unlock_stager(impl);
        return EXPERT_HOST_STAGING_RESIDENCY;
    }
    result = expert_residency_get_snapshot(impl->registry, id, &snapshot);
    if (result != EXPERT_RESIDENCY_OK ||
        snapshot.state != EXPERT_RESIDENCY_EVICTING ||
        snapshot.in_flight_references) {
        unlock_stager(impl);
        return result == EXPERT_RESIDENCY_OK
                   ? EXPERT_HOST_STAGING_BUSY
                   : map_residency_result(result);
    }
    slot = &impl->slots[index];
    slot->state = HOST_SLOT_EVICTING;
    allocation = slot->allocation;
    byte_count = slot->byte_count;
    unlock_stager(impl);

    impl->allocator.release(impl->allocator.context, allocation, byte_count);

    lock_stager(impl);
    memset(slot, 0, sizeof(*slot));
    impl->bytes_reserved -= byte_count;
    unlock_stager(impl);
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_get_stats(
    expert_host_stager *stager, expert_host_staging_stats *stats) {
    expert_host_stager_impl *impl;
    size_t i;
    if (!stager || !stager->implementation || !stats)
        return EXPERT_HOST_STAGING_INVALID;
    impl = stager->implementation;
    lock_stager(impl);
    memset(stats, 0, sizeof(*stats));
    stats->slot_capacity = impl->slot_capacity;
    stats->byte_capacity = impl->byte_capacity;
    stats->bytes_reserved = impl->bytes_reserved;
    stats->peak_bytes_reserved = impl->peak_bytes_reserved;
    stats->successful_loads = impl->successful_loads;
    stats->allocation_failures = impl->allocation_failures;
    stats->evictions = impl->evictions;
    for (i = 0; i < impl->slot_capacity; ++i) {
        expert_residency_snapshot snapshot;
        expert_host_slot *slot = &impl->slots[i];
        if (slot->state == HOST_SLOT_EMPTY) continue;
        if (slot->state == HOST_SLOT_LOADING) ++stats->loading_slots;
        if (slot->state == HOST_SLOT_READY) ++stats->resident_slots;
        if (slot->state == HOST_SLOT_REPLICA) ++stats->replica_slots;
        if (expert_residency_get_snapshot(impl->registry, slot->id,
                                          &snapshot) == EXPERT_RESIDENCY_OK) {
            if (snapshot.in_flight_references >
                SIZE_MAX - stats->in_flight_references)
                stats->in_flight_references = SIZE_MAX;
            else
                stats->in_flight_references +=
                    snapshot.in_flight_references;
        }
    }
    unlock_stager(impl);
    return EXPERT_HOST_STAGING_OK;
}

expert_host_staging_result expert_host_stager_destroy(
    expert_host_stager *stager) {
    expert_host_stager_impl *impl;
    size_t i;
    if (!stager || !stager->implementation)
        return EXPERT_HOST_STAGING_INVALID;
    impl = stager->implementation;
    lock_stager(impl);
    for (i = 0; i < impl->slot_capacity; ++i) {
        if (impl->slots[i].state != HOST_SLOT_EMPTY) {
            unlock_stager(impl);
            return EXPERT_HOST_STAGING_BUSY;
        }
    }
    stager->implementation = NULL;
    unlock_stager(impl);
    free(impl->slots);
    free(impl);
    return EXPERT_HOST_STAGING_OK;
}
