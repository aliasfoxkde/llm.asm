#include "expert_residency.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    expert_residency_snapshot snapshot;
    int valid;
} expert_residency_entry;

typedef struct {
    expert_residency_id id;
    uint64_t generation;
    uint64_t lease_id;
    size_t next_free;
} expert_residency_active_lease;

typedef struct {
    expert_residency_entry *entries;
    expert_residency_active_lease *leases;
    size_t expert_capacity;
    size_t lease_capacity;
    size_t free_lease_head;
    uint64_t next_generation;
    uint64_t next_lease_id;
    atomic_bool locked;
} expert_residency_impl;

static void lock_registry(expert_residency_impl *impl) {
    while (atomic_exchange_explicit(&impl->locked, 1, memory_order_acquire)) {
    }
}

static void unlock_registry(expert_residency_impl *impl) {
    atomic_store_explicit(&impl->locked, 0, memory_order_release);
}

static int id_equal(expert_residency_id left, expert_residency_id right) {
    return left.model_id == right.model_id &&
           left.layer_index == right.layer_index &&
           left.expert_index == right.expert_index;
}

static size_t find_entry(const expert_residency_impl *impl,
                         expert_residency_id id) {
    size_t i;
    for (i = 0; i < impl->expert_capacity; ++i) {
        if (impl->entries[i].valid &&
            id_equal(impl->entries[i].snapshot.descriptor.id, id))
            return i;
    }
    return SIZE_MAX;
}

static size_t find_free_entry(const expert_residency_impl *impl) {
    size_t i;
    for (i = 0; i < impl->expert_capacity; ++i) {
        if (!impl->entries[i].valid) return i;
    }
    return SIZE_MAX;
}

static uint64_t issue_id(uint64_t *next) {
    uint64_t id = *next;
    if (!id) return 0;
    *next = id == UINT64_MAX ? 0 : id + 1;
    return id;
}

static int valid_target(expert_residency_tier tier, uint64_t device_id) {
    return (tier == EXPERT_RESIDENCY_HOST_RAM && device_id == 0) ||
           tier == EXPERT_RESIDENCY_GPU_VRAM;
}

expert_residency_result expert_residency_init(
    expert_residency_registry *registry, size_t expert_capacity,
    size_t lease_capacity) {
    expert_residency_impl *impl;
    size_t i;
    if (!registry || registry->implementation || !expert_capacity ||
        !lease_capacity)
        return EXPERT_RESIDENCY_INVALID;
    if (expert_capacity > SIZE_MAX / sizeof(expert_residency_entry) ||
        lease_capacity > SIZE_MAX / sizeof(expert_residency_active_lease))
        return EXPERT_RESIDENCY_OVERFLOW;
    impl = calloc(1, sizeof(*impl));
    if (!impl) return EXPERT_RESIDENCY_MEMORY;
    impl->entries = calloc(expert_capacity, sizeof(*impl->entries));
    impl->leases = calloc(lease_capacity, sizeof(*impl->leases));
    if (!impl->entries || !impl->leases) {
        free(impl->leases);
        free(impl->entries);
        free(impl);
        return EXPERT_RESIDENCY_MEMORY;
    }
    impl->expert_capacity = expert_capacity;
    impl->lease_capacity = lease_capacity;
    impl->free_lease_head = 0;
    for (i = 0; i < lease_capacity; ++i)
        impl->leases[i].next_free =
            i + 1 < lease_capacity ? i + 1 : SIZE_MAX;
    impl->next_generation = 1;
    impl->next_lease_id = 1;
    atomic_init(&impl->locked, 0);
    registry->implementation = impl;
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_register(
    expert_residency_registry *registry,
    const expert_residency_descriptor *descriptor) {
    expert_residency_impl *impl;
    expert_residency_entry *entry;
    size_t index;
    uint64_t generation;
    if (!registry || !registry->implementation || !descriptor ||
        !descriptor->id.model_id || !descriptor->byte_size)
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    if (find_entry(impl, descriptor->id) != SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    index = find_free_entry(impl);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_CAPACITY;
    }
    generation = issue_id(&impl->next_generation);
    if (!generation) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_OVERFLOW;
    }
    entry = &impl->entries[index];
    memset(&entry->snapshot, 0, sizeof(entry->snapshot));
    entry->snapshot.descriptor = *descriptor;
    entry->snapshot.tier = EXPERT_RESIDENCY_COLD_FILE;
    entry->snapshot.target_tier = EXPERT_RESIDENCY_COLD_FILE;
    entry->snapshot.generation = generation;
    entry->snapshot.state = EXPERT_RESIDENCY_COLD;
    entry->valid = 1;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_begin_load(
    expert_residency_registry *registry, expert_residency_id id,
    expert_residency_tier target_tier, uint64_t target_device_id) {
    expert_residency_impl *impl;
    expert_residency_snapshot *snapshot;
    size_t index;
    if (!registry || !registry->implementation || !id.model_id ||
        !valid_target(target_tier, target_device_id))
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot = &impl->entries[index].snapshot;
    if (snapshot->state != EXPERT_RESIDENCY_COLD &&
        snapshot->state != EXPERT_RESIDENCY_FAILED) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot->target_tier = target_tier;
    snapshot->target_device_id = target_device_id;
    snapshot->state = EXPERT_RESIDENCY_LOADING;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_finish_load(
    expert_residency_registry *registry, expert_residency_id id, int success) {
    expert_residency_impl *impl;
    expert_residency_snapshot *snapshot;
    size_t index;
    if (!registry || !registry->implementation || !id.model_id ||
        (success != 0 && success != 1))
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot = &impl->entries[index].snapshot;
    if (snapshot->state != EXPERT_RESIDENCY_LOADING) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    if (success) {
        snapshot->tier = snapshot->target_tier;
        snapshot->device_id = snapshot->target_device_id;
        snapshot->state = EXPERT_RESIDENCY_READY;
    } else {
        snapshot->tier = EXPERT_RESIDENCY_COLD_FILE;
        snapshot->device_id = 0;
        snapshot->state = EXPERT_RESIDENCY_FAILED;
    }
    snapshot->target_tier = EXPERT_RESIDENCY_COLD_FILE;
    snapshot->target_device_id = 0;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_begin_move(
    expert_residency_registry *registry, expert_residency_id id,
    expert_residency_tier target_tier, uint64_t target_device_id) {
    expert_residency_impl *impl;
    expert_residency_snapshot *snapshot;
    size_t index;
    if (!registry || !registry->implementation || !id.model_id ||
        !valid_target(target_tier, target_device_id))
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot = &impl->entries[index].snapshot;
    if (snapshot->state != EXPERT_RESIDENCY_READY) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    if (snapshot->in_flight_references) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_BUSY;
    }
    if (snapshot->tier == target_tier &&
        snapshot->device_id == target_device_id) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot->target_tier = target_tier;
    snapshot->target_device_id = target_device_id;
    snapshot->state = EXPERT_RESIDENCY_MOVING;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_finish_move(
    expert_residency_registry *registry, expert_residency_id id, int success) {
    expert_residency_impl *impl;
    expert_residency_snapshot *snapshot;
    size_t index;
    if (!registry || !registry->implementation || !id.model_id ||
        (success != 0 && success != 1))
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot = &impl->entries[index].snapshot;
    if (snapshot->state != EXPERT_RESIDENCY_MOVING) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    if (success) {
        snapshot->tier = snapshot->target_tier;
        snapshot->device_id = snapshot->target_device_id;
    }
    snapshot->target_tier = EXPERT_RESIDENCY_COLD_FILE;
    snapshot->target_device_id = 0;
    snapshot->state = EXPERT_RESIDENCY_READY;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_acquire(
    expert_residency_registry *registry, expert_residency_id id,
    expert_residency_lease *lease) {
    expert_residency_impl *impl;
    expert_residency_snapshot *snapshot;
    size_t index;
    size_t lease_index;
    uint64_t lease_id;
    if (!registry || !registry->implementation || !id.model_id || !lease ||
        lease->id.model_id || lease->id.layer_index ||
        lease->id.expert_index || lease->generation || lease->lease_id)
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot = &impl->entries[index].snapshot;
    if (snapshot->state != EXPERT_RESIDENCY_READY) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    if (impl->free_lease_head == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_BUSY;
    }
    if (snapshot->in_flight_references == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_OVERFLOW;
    }
    lease_id = issue_id(&impl->next_lease_id);
    if (!lease_id) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_OVERFLOW;
    }
    lease_index = impl->free_lease_head;
    impl->free_lease_head = impl->leases[lease_index].next_free;
    impl->leases[lease_index].generation = snapshot->generation;
    impl->leases[lease_index].id = id;
    impl->leases[lease_index].lease_id = lease_id;
    impl->leases[lease_index].next_free = SIZE_MAX;
    ++snapshot->in_flight_references;
    lease->id = id;
    lease->generation = snapshot->generation;
    lease->lease_id = lease_id;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_release(
    expert_residency_registry *registry, expert_residency_lease *lease) {
    expert_residency_impl *impl;
    expert_residency_snapshot *snapshot;
    size_t i;
    size_t entry_index;
    if (!registry || !registry->implementation || !lease ||
        !lease->id.model_id || !lease->generation || !lease->lease_id)
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    for (i = 0; i < impl->lease_capacity; ++i) {
        if (impl->leases[i].lease_id == lease->lease_id) break;
    }
    if (i == impl->lease_capacity ||
        impl->leases[i].generation != lease->generation ||
        !id_equal(impl->leases[i].id, lease->id)) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_INVALID;
    }
    entry_index = find_entry(impl, lease->id);
    if (entry_index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot = &impl->entries[entry_index].snapshot;
    if (snapshot->generation != lease->generation ||
        !snapshot->in_flight_references) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    --snapshot->in_flight_references;
    memset(&impl->leases[i], 0, sizeof(impl->leases[i]));
    impl->leases[i].next_free = impl->free_lease_head;
    impl->free_lease_head = i;
    memset(lease, 0, sizeof(*lease));
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_begin_evict(
    expert_residency_registry *registry, expert_residency_id id) {
    expert_residency_impl *impl;
    expert_residency_snapshot *snapshot;
    size_t index;
    if (!registry || !registry->implementation || !id.model_id)
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot = &impl->entries[index].snapshot;
    if (snapshot->state != EXPERT_RESIDENCY_READY) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    if (snapshot->in_flight_references) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_BUSY;
    }
    snapshot->state = EXPERT_RESIDENCY_EVICTING;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_finish_evict(
    expert_residency_registry *registry, expert_residency_id id, int success) {
    expert_residency_impl *impl;
    expert_residency_snapshot *snapshot;
    size_t index;
    if (!registry || !registry->implementation || !id.model_id ||
        (success != 0 && success != 1))
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    snapshot = &impl->entries[index].snapshot;
    if (snapshot->state != EXPERT_RESIDENCY_EVICTING) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    if (success) {
        snapshot->tier = EXPERT_RESIDENCY_COLD_FILE;
        snapshot->device_id = 0;
        snapshot->state = EXPERT_RESIDENCY_COLD;
    } else {
        snapshot->state = EXPERT_RESIDENCY_READY;
    }
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_set_priority(
    expert_residency_registry *registry, expert_residency_id id,
    uint32_t eviction_priority) {
    expert_residency_impl *impl;
    size_t index;
    if (!registry || !registry->implementation || !id.model_id)
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    impl->entries[index].snapshot.descriptor.eviction_priority =
        eviction_priority;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_get_snapshot(
    expert_residency_registry *registry, expert_residency_id id,
    expert_residency_snapshot *snapshot) {
    expert_residency_impl *impl;
    size_t index;
    if (!registry || !registry->implementation || !id.model_id || !snapshot)
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    index = find_entry(impl, id);
    if (index == SIZE_MAX) {
        unlock_registry(impl);
        return EXPERT_RESIDENCY_STATE;
    }
    *snapshot = impl->entries[index].snapshot;
    unlock_registry(impl);
    return EXPERT_RESIDENCY_OK;
}

expert_residency_result expert_residency_destroy(
    expert_residency_registry *registry) {
    expert_residency_impl *impl;
    size_t i;
    if (!registry || !registry->implementation)
        return EXPERT_RESIDENCY_INVALID;
    impl = registry->implementation;
    lock_registry(impl);
    for (i = 0; i < impl->expert_capacity; ++i) {
        expert_residency_state state;
        if (!impl->entries[i].valid) continue;
        state = impl->entries[i].snapshot.state;
        if (impl->entries[i].snapshot.in_flight_references ||
            (state != EXPERT_RESIDENCY_COLD &&
             state != EXPERT_RESIDENCY_FAILED)) {
            unlock_registry(impl);
            return EXPERT_RESIDENCY_BUSY;
        }
    }
    registry->implementation = NULL;
    unlock_registry(impl);
    free(impl->leases);
    free(impl->entries);
    free(impl);
    return EXPERT_RESIDENCY_OK;
}
