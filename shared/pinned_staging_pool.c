#include "pinned_staging_pool.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int is_power_of_two(size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

static int checked_round_up(size_t value, size_t alignment, size_t *rounded) {
    size_t remainder = value % alignment;
    size_t padding = remainder ? alignment - remainder : 0;
    if (value > SIZE_MAX - padding) return 0;
    *rounded = value + padding;
    return 1;
}

pinned_staging_result pinned_staging_pool_init(
    pinned_staging_pool *pool, const pinned_staging_backend *backend,
    size_t max_pinned_bytes, size_t max_slots, size_t alignment) {
    if (!pool || !backend || pool->slots || pool->slot_count ||
        !backend->allocate || !backend->register_host ||
        !backend->unregister_host || !backend->deallocate ||
        !max_pinned_bytes || !max_slots || !is_power_of_two(alignment) ||
        max_slots > SIZE_MAX / sizeof(*pool->slots))
        return PINNED_STAGING_INVALID;
    pool->slots = calloc(max_slots, sizeof(*pool->slots));
    if (!pool->slots) return PINNED_STAGING_BACKEND;
    pool->backend = *backend;
    pool->max_slots = max_slots;
    pool->alignment = alignment;
    pool->max_pinned_bytes = max_pinned_bytes;
    pool->next_generation = 1;
    return PINNED_STAGING_OK;
}

pinned_staging_result pinned_staging_acquire(pinned_staging_pool *pool,
                                             size_t minimum_bytes,
                                             pinned_staging_lease *lease) {
    size_t i;
    size_t rounded;
    size_t free_slot = SIZE_MAX;
    pinned_staging_slot *slot;

    if (!pool || !pool->slots || !lease || !minimum_bytes || lease->address)
        return PINNED_STAGING_INVALID;
    for (i = 0; i < pool->slot_count; ++i) {
        if (!pool->slots[i].in_use && pool->slots[i].capacity >= minimum_bytes) {
            slot = &pool->slots[i];
            slot->in_use = 1;
            slot->active_bytes = minimum_bytes;
            slot->generation = pool->next_generation++;
            if (!pool->next_generation) pool->next_generation = 1;
            lease->address = slot->address;
            lease->size = minimum_bytes;
            lease->slot_index = i;
            lease->generation = slot->generation;
            return PINNED_STAGING_OK;
        }
        if (!pool->slots[i].in_use && free_slot == SIZE_MAX) free_slot = i;
    }
    if (!checked_round_up(minimum_bytes, pool->alignment, &rounded))
        return PINNED_STAGING_OVERFLOW;
    if (free_slot == SIZE_MAX) {
        if (pool->slot_count == pool->max_slots) return PINNED_STAGING_CAPACITY;
        free_slot = pool->slot_count++;
    }
    slot = &pool->slots[free_slot];
    if (slot->capacity < rounded) {
        if (slot->registered) {
            if (pool->backend.unregister_host(pool->backend.context,
                                              slot->address) != 0)
                return PINNED_STAGING_BACKEND;
            slot->registered = 0;
            pool->pinned_bytes -= slot->capacity;
        }
        if (slot->address) {
            pool->backend.deallocate(pool->backend.context, slot->address);
            slot->address = NULL;
            slot->capacity = 0;
        }
        if (rounded > pool->max_pinned_bytes - pool->pinned_bytes)
            return PINNED_STAGING_CAPACITY;
        void *address = pool->backend.allocate(pool->backend.context, rounded,
                                              pool->alignment);
        if (!address) return PINNED_STAGING_BACKEND;
        if ((uintptr_t)address % pool->alignment) {
            pool->backend.deallocate(pool->backend.context, address);
            return PINNED_STAGING_BACKEND;
        }
        if (pool->backend.register_host(pool->backend.context, address,
                                        rounded) != 0) {
            pool->backend.deallocate(pool->backend.context, address);
            return PINNED_STAGING_BACKEND;
        }
        slot->address = address;
        slot->capacity = rounded;
        slot->registered = 1;
        pool->pinned_bytes += rounded;
        if (pool->pinned_bytes > pool->peak_pinned_bytes)
            pool->peak_pinned_bytes = pool->pinned_bytes;
    }
    slot->in_use = 1;
    slot->active_bytes = minimum_bytes;
    slot->generation = pool->next_generation++;
    if (!pool->next_generation) pool->next_generation = 1;
    lease->address = slot->address;
    lease->size = minimum_bytes;
    lease->slot_index = free_slot;
    lease->generation = slot->generation;
    return PINNED_STAGING_OK;
}

pinned_staging_result pinned_staging_release(pinned_staging_pool *pool,
                                             pinned_staging_lease *lease) {
    pinned_staging_slot *slot;
    if (!pool || !pool->slots || !lease || !lease->address ||
        lease->slot_index >= pool->slot_count)
        return PINNED_STAGING_INVALID;
    slot = &pool->slots[lease->slot_index];
    if (!slot->in_use || slot->address != lease->address ||
        slot->generation != lease->generation ||
        slot->active_bytes != lease->size)
        return PINNED_STAGING_INVALID;
    slot->in_use = 0;
    slot->active_bytes = 0;
    memset(lease, 0, sizeof(*lease));
    return PINNED_STAGING_OK;
}

pinned_staging_result pinned_staging_pool_destroy(pinned_staging_pool *pool) {
    size_t i;
    if (!pool || !pool->slots) return PINNED_STAGING_INVALID;
    for (i = 0; i < pool->slot_count; ++i) {
        if (pool->slots[i].in_use) return PINNED_STAGING_BUSY;
    }
    for (i = 0; i < pool->slot_count; ++i) {
        pinned_staging_slot *slot = &pool->slots[i];
        if (slot->registered &&
            pool->backend.unregister_host(pool->backend.context,
                                          slot->address) != 0)
            return PINNED_STAGING_BACKEND;
        if (slot->registered) {
            slot->registered = 0;
            pool->pinned_bytes -= slot->capacity;
        }
        if (slot->address) {
            pool->backend.deallocate(pool->backend.context, slot->address);
            slot->address = NULL;
            slot->capacity = 0;
        }
    }
    free(pool->slots);
    memset(pool, 0, sizeof(*pool));
    return PINNED_STAGING_OK;
}
