#ifndef LLMA_EXPERT_DEVICE_PROMOTION_H
#define LLMA_EXPERT_DEVICE_PROMOTION_H

#include "expert_host_staging.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EXPERT_DEVICE_PROMOTION_OK = 0,
    EXPERT_DEVICE_PROMOTION_INVALID = 1,
    EXPERT_DEVICE_PROMOTION_BUSY = 2,
    EXPERT_DEVICE_PROMOTION_CAPACITY = 3,
    EXPERT_DEVICE_PROMOTION_BACKEND = 4,
    EXPERT_DEVICE_PROMOTION_RESIDENCY = 5
} expert_device_promotion_result;

/* address is an opaque backend device address, not host-dereferenceable.
 * allocate returning failure must leave no allocation owned by the caller. */
typedef struct {
    void *context;
    int (*allocate)(void *context, size_t byte_count, uint64_t *address);
    int (*copy_from_host)(void *context, uint64_t address,
                          const void *source, size_t byte_count);
    int (*synchronize)(void *context);
    void (*release)(void *context, uint64_t address, size_t byte_count);
} expert_device_promotion_backend;

typedef struct {
    void *implementation;
} expert_device_promoter;

typedef struct {
    expert_residency_lease residency;
    uint64_t device_address;
    size_t byte_count;
} expert_device_lease;

typedef struct {
    size_t slot_capacity;
    size_t byte_capacity;
    size_t resident_slots;
    size_t in_flight_references;
    size_t bytes_reserved;
    size_t peak_bytes_reserved;
    uint64_t successful_promotions;
    uint64_t evictions;
} expert_device_promotion_stats;

/* Calls are thread-safe. Initialize promoter and leases to zero. Registry
 * lifecycle for managed experts must go through the promoter/stager APIs.
 * The source host copy remains as a private rollback replica until eviction.
 * Backend addresses are opaque. A failed synchronize callback must guarantee
 * that no backend operation can still access the destination; release must not
 * fail. A copy callback may fail after starting work; synchronize is still
 * called after every attempted copy and must make the destination quiescent,
 * even when it reports failure. Callbacks may run concurrently and must be
 * thread-safe; they must not reenter this promoter. Destroy is externally
 * serialized after eviction. */
expert_device_promotion_result expert_device_promoter_init(
    expert_device_promoter *promoter,
    expert_residency_registry *registry, expert_host_stager *host_stager,
    uint64_t device_id, size_t slot_capacity, size_t byte_capacity,
    const expert_device_promotion_backend *backend);
expert_device_promotion_result expert_device_promoter_promote(
    expert_device_promoter *promoter, expert_residency_id id);
expert_device_promotion_result expert_device_promoter_acquire(
    expert_device_promoter *promoter, expert_residency_id id,
    expert_device_lease *lease);
expert_device_promotion_result expert_device_promoter_release(
    expert_device_promoter *promoter, expert_device_lease *lease);
expert_device_promotion_result expert_device_promoter_evict(
    expert_device_promoter *promoter, expert_residency_id id);
expert_device_promotion_result expert_device_promoter_get_stats(
    expert_device_promoter *promoter, expert_device_promotion_stats *stats);
expert_device_promotion_result expert_device_promoter_destroy(
    expert_device_promoter *promoter);

#ifdef __cplusplus
}
#endif

#endif
