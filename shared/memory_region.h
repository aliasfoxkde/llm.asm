#ifndef LLMA_MEMORY_REGION_H
#define LLMA_MEMORY_REGION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MEMORY_REGION_OK = 0,
    MEMORY_REGION_INVALID = 1,
    MEMORY_REGION_STATE = 2,
    MEMORY_REGION_BUSY = 3,
    MEMORY_REGION_CAPACITY = 4,
    MEMORY_REGION_OVERFLOW = 5
} memory_region_result;

typedef enum {
    MEMORY_REGION_UNINITIALIZED = 0,
    MEMORY_REGION_LIVE = 1,
    MEMORY_REGION_RETIRING = 2,
    MEMORY_REGION_RELEASED = 3
} memory_region_state;

typedef enum {
    MEMORY_REGION_HOST_ANONYMOUS = 1,
    MEMORY_REGION_HOST_FILE = 2,
    MEMORY_REGION_DEVICE_LOCAL = 3
} memory_region_backing;

typedef enum {
    MEMORY_REGION_IMMUTABLE = 1,
    MEMORY_REGION_MUTABLE = 2
} memory_region_mutability;

typedef enum {
    MEMORY_REGION_UNPINNED = 0,
    MEMORY_REGION_PINNED = 1
} memory_region_pin_state;

typedef struct {
    uint64_t device_id;
    uintptr_t address;
    size_t size;
} memory_region_mapping;

/*
 * Non-owning lifecycle descriptor. The caller owns backing and mapping storage.
 * Serialize all operations externally; references cover in-flight CPU/GPU use.
 */
typedef struct {
    uintptr_t backing_address;
    size_t size;
    size_t alignment;
    uint64_t generation;
    uint64_t owner_id;
    uint64_t device_owner_id;
    size_t in_flight_references;
    memory_region_mapping *mappings;
    size_t mapping_count;
    size_t mapping_capacity;
    memory_region_state state;
    memory_region_backing backing;
    memory_region_mutability mutability;
    memory_region_pin_state pin_state;
} memory_region;

/*
 * Initialize a zeroed descriptor. Mapping storage is caller-owned and may be
 * NULL only when capacity is zero. No memory is allocated or freed here.
 */
memory_region_result memory_region_init(
    memory_region *region, memory_region_backing backing,
    memory_region_mutability mutability, uint64_t owner_id,
    uint64_t device_owner_id, uintptr_t address, size_t size,
    size_t alignment, memory_region_pin_state pin_state, uint64_t generation,
    memory_region_mapping *mappings, size_t mapping_capacity);

memory_region_result memory_region_map(memory_region *region,
                                       uint64_t device_id,
                                       uintptr_t device_address,
                                       size_t mapped_size);
memory_region_result memory_region_set_pin_state(
    memory_region *region, memory_region_pin_state pin_state);
memory_region_result memory_region_unmap(memory_region *region,
                                         uint64_t device_id);
memory_region_result memory_region_acquire(memory_region *region);
memory_region_result memory_region_release(memory_region *region);
memory_region_result memory_region_begin_retire(memory_region *region);
memory_region_result memory_region_finalize(memory_region *region);

#ifdef __cplusplus
}
#endif

#endif
