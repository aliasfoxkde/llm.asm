#include "memory_region.h"

#include <stdint.h>
#include <string.h>

static int is_power_of_two(size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

static int is_host_backing(memory_region_backing backing) {
    return backing == MEMORY_REGION_HOST_ANONYMOUS ||
           backing == MEMORY_REGION_HOST_FILE;
}

memory_region_result memory_region_init(
    memory_region *region, memory_region_backing backing,
    memory_region_mutability mutability, uint64_t owner_id,
    uint64_t device_owner_id, uintptr_t address, size_t size,
    size_t alignment, memory_region_pin_state pin_state, uint64_t generation,
    memory_region_mapping *mappings, size_t mapping_capacity) {
    if (!region || region->state != MEMORY_REGION_UNINITIALIZED || !owner_id ||
        !address || !size || !is_power_of_two(alignment) ||
        address % alignment != 0 || !generation ||
        (mapping_capacity != 0 && !mappings) ||
        (mapping_capacity == 0 && mappings) ||
        (pin_state != MEMORY_REGION_UNPINNED &&
         pin_state != MEMORY_REGION_PINNED) ||
        (mutability != MEMORY_REGION_IMMUTABLE &&
         mutability != MEMORY_REGION_MUTABLE))
        return MEMORY_REGION_INVALID;

    if (backing == MEMORY_REGION_DEVICE_LOCAL) {
        if (!device_owner_id || pin_state != MEMORY_REGION_UNPINNED)
            return MEMORY_REGION_INVALID;
    } else if (is_host_backing(backing)) {
        if (device_owner_id) return MEMORY_REGION_INVALID;
    } else {
        return MEMORY_REGION_INVALID;
    }

    if (mapping_capacity > SIZE_MAX / sizeof(*mappings))
        return MEMORY_REGION_OVERFLOW;

    if (mapping_capacity) memset(mappings, 0, mapping_capacity * sizeof(*mappings));
    memset(region, 0, sizeof(*region));
    region->backing_address = address;
    region->size = size;
    region->alignment = alignment;
    region->generation = generation;
    region->owner_id = owner_id;
    region->device_owner_id = device_owner_id;
    region->mappings = mappings;
    region->mapping_capacity = mapping_capacity;
    region->state = MEMORY_REGION_LIVE;
    region->backing = backing;
    region->mutability = mutability;
    region->pin_state = pin_state;
    return MEMORY_REGION_OK;
}

memory_region_result memory_region_map(memory_region *region,
                                       uint64_t device_id,
                                       uintptr_t device_address,
                                       size_t mapped_size) {
    size_t i;
    if (!region || !device_id || !device_address || !mapped_size)
        return MEMORY_REGION_INVALID;
    if (region->state != MEMORY_REGION_LIVE) return MEMORY_REGION_STATE;
    if (!is_host_backing(region->backing)) return MEMORY_REGION_STATE;
    if (region->in_flight_references) return MEMORY_REGION_BUSY;
    if (device_address % region->alignment || mapped_size < region->size)
        return MEMORY_REGION_INVALID;
    for (i = 0; i < region->mapping_count; ++i) {
        if (region->mappings[i].device_id == device_id)
            return MEMORY_REGION_STATE;
    }
    if (region->mapping_count == region->mapping_capacity)
        return MEMORY_REGION_CAPACITY;
    region->mappings[region->mapping_count].device_id = device_id;
    region->mappings[region->mapping_count].address = device_address;
    region->mappings[region->mapping_count].size = mapped_size;
    ++region->mapping_count;
    return MEMORY_REGION_OK;
}

memory_region_result memory_region_set_pin_state(
    memory_region *region, memory_region_pin_state pin_state) {
    if (!region || (pin_state != MEMORY_REGION_UNPINNED &&
                    pin_state != MEMORY_REGION_PINNED))
        return MEMORY_REGION_INVALID;
    if (region->state != MEMORY_REGION_LIVE &&
        !(region->state == MEMORY_REGION_RETIRING &&
          pin_state == MEMORY_REGION_UNPINNED))
        return MEMORY_REGION_STATE;
    if (!is_host_backing(region->backing)) return MEMORY_REGION_STATE;
    if (region->pin_state == pin_state) return MEMORY_REGION_OK;
    if (region->in_flight_references || region->mapping_count)
        return MEMORY_REGION_BUSY;
    region->pin_state = pin_state;
    return MEMORY_REGION_OK;
}

memory_region_result memory_region_unmap(memory_region *region,
                                         uint64_t device_id) {
    size_t i;
    if (!region || !device_id) return MEMORY_REGION_INVALID;
    if (region->state != MEMORY_REGION_LIVE &&
        region->state != MEMORY_REGION_RETIRING)
        return MEMORY_REGION_STATE;
    if (region->in_flight_references) return MEMORY_REGION_BUSY;
    for (i = 0; i < region->mapping_count; ++i) {
        if (region->mappings[i].device_id == device_id) {
            --region->mapping_count;
            if (i != region->mapping_count) {
                region->mappings[i] = region->mappings[region->mapping_count];
            }
            memset(&region->mappings[region->mapping_count], 0,
                   sizeof(*region->mappings));
            return MEMORY_REGION_OK;
        }
    }
    return MEMORY_REGION_STATE;
}

memory_region_result memory_region_acquire(memory_region *region) {
    if (!region) return MEMORY_REGION_INVALID;
    if (region->state != MEMORY_REGION_LIVE) return MEMORY_REGION_STATE;
    if (region->in_flight_references == SIZE_MAX)
        return MEMORY_REGION_OVERFLOW;
    ++region->in_flight_references;
    return MEMORY_REGION_OK;
}

memory_region_result memory_region_release(memory_region *region) {
    if (!region) return MEMORY_REGION_INVALID;
    if (region->state != MEMORY_REGION_LIVE &&
        region->state != MEMORY_REGION_RETIRING)
        return MEMORY_REGION_STATE;
    if (!region->in_flight_references) return MEMORY_REGION_STATE;
    --region->in_flight_references;
    return MEMORY_REGION_OK;
}

memory_region_result memory_region_begin_retire(memory_region *region) {
    if (!region) return MEMORY_REGION_INVALID;
    if (region->state != MEMORY_REGION_LIVE) return MEMORY_REGION_STATE;
    region->state = MEMORY_REGION_RETIRING;
    return MEMORY_REGION_OK;
}

memory_region_result memory_region_finalize(memory_region *region) {
    if (!region) return MEMORY_REGION_INVALID;
    if (region->state != MEMORY_REGION_RETIRING) return MEMORY_REGION_STATE;
    if (region->in_flight_references || region->mapping_count ||
        region->pin_state != MEMORY_REGION_UNPINNED)
        return MEMORY_REGION_BUSY;
    region->backing_address = 0;
    region->size = 0;
    region->alignment = 0;
    region->owner_id = 0;
    region->device_owner_id = 0;
    region->generation = 0;
    region->mappings = NULL;
    region->mapping_capacity = 0;
    region->state = MEMORY_REGION_RELEASED;
    return MEMORY_REGION_OK;
}
