#ifndef LLMA_PINNED_STAGING_POOL_H
#define LLMA_PINNED_STAGING_POOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PINNED_STAGING_OK = 0,
    PINNED_STAGING_INVALID = 1,
    PINNED_STAGING_CAPACITY = 2,
    PINNED_STAGING_BACKEND = 3,
    PINNED_STAGING_BUSY = 4,
    PINNED_STAGING_OVERFLOW = 5
} pinned_staging_result;

/* The backend owns its allocation and registration semantics. */
typedef struct {
    void *context;
    void *(*allocate)(void *context, size_t size, size_t alignment);
    int (*register_host)(void *context, void *address, size_t size);
    int (*unregister_host)(void *context, void *address);
    void (*deallocate)(void *context, void *address);
} pinned_staging_backend;

typedef struct {
    void *address;
    size_t capacity;
    size_t active_bytes;
    uint64_t generation;
    int in_use;
    int registered;
} pinned_staging_slot;

typedef struct {
    pinned_staging_backend backend;
    pinned_staging_slot *slots;
    size_t slot_count;
    size_t max_slots;
    size_t alignment;
    size_t max_pinned_bytes;
    size_t pinned_bytes;
    size_t peak_pinned_bytes;
    uint64_t next_generation;
} pinned_staging_pool;

typedef struct {
    void *address;
    size_t size;
    size_t slot_index;
    uint64_t generation;
} pinned_staging_lease;

/* Callers serialize pool operations and zero-initialize pool before init. */
pinned_staging_result pinned_staging_pool_init(
    pinned_staging_pool *pool, const pinned_staging_backend *backend,
    size_t max_pinned_bytes, size_t max_slots, size_t alignment);
pinned_staging_result pinned_staging_acquire(pinned_staging_pool *pool,
                                             size_t minimum_bytes,
                                             pinned_staging_lease *lease);
pinned_staging_result pinned_staging_release(pinned_staging_pool *pool,
                                             pinned_staging_lease *lease);
/* Returns BUSY while any lease is active; unregister failures retain state. */
pinned_staging_result pinned_staging_pool_destroy(pinned_staging_pool *pool);

#ifdef __cplusplus
}
#endif

#endif
