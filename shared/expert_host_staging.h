#ifndef LLMA_EXPERT_HOST_STAGING_H
#define LLMA_EXPERT_HOST_STAGING_H

#include "expert_residency.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EXPERT_HOST_STAGING_OK = 0,
    EXPERT_HOST_STAGING_INVALID = 1,
    EXPERT_HOST_STAGING_BUSY = 2,
    EXPERT_HOST_STAGING_CAPACITY = 3,
    EXPERT_HOST_STAGING_BACKEND = 4,
    EXPERT_HOST_STAGING_OVERFLOW = 5,
    EXPERT_HOST_STAGING_RESIDENCY = 6
} expert_host_staging_result;

typedef struct {
    void *context;
    void *(*allocate)(void *context, size_t byte_count);
    void (*release)(void *context, void *allocation, size_t byte_count);
} expert_host_staging_allocator;

typedef struct {
    void *implementation;
} expert_host_stager;

typedef struct {
    expert_residency_lease residency;
    const void *bytes;
    size_t byte_count;
} expert_host_staging_lease;

typedef struct {
    size_t slot_capacity;
    size_t byte_capacity;
    size_t resident_slots;
    size_t replica_slots;
    size_t loading_slots;
    size_t in_flight_references;
    size_t bytes_reserved;
    size_t peak_bytes_reserved;
    uint64_t successful_loads;
    uint64_t allocation_failures;
    uint64_t evictions;
} expert_host_staging_stats;

/* Stager calls are thread-safe. Initialize stager and leases to zero. The
 * source mapping must remain readable until stage returns. Allocator callbacks
 * may run concurrently and must be thread-safe; release must not fail.
 * Registry lifecycle changes for stager-owned experts must go through this
 * API. Lease bytes are valid only until release. Destroy is externally
 * serialized and requires all staged experts to be evicted. */
expert_host_staging_result expert_host_stager_init(
    expert_host_stager *stager, expert_residency_registry *registry,
    size_t slot_capacity, size_t byte_capacity,
    const expert_host_staging_allocator *allocator);
expert_host_staging_result expert_host_stager_stage(
    expert_host_stager *stager, expert_residency_id id,
    const void *source_mapping, size_t source_size, size_t source_offset,
    size_t byte_count);
expert_host_staging_result expert_host_stager_acquire(
    expert_host_stager *stager, expert_residency_id id,
    expert_host_staging_lease *lease);
expert_host_staging_result expert_host_stager_release(
    expert_host_stager *stager, expert_host_staging_lease *lease);
expert_host_staging_result expert_host_stager_evict(
    expert_host_stager *stager, expert_residency_id id);
/* Promotion owners mark a still-retained host copy as a replica after the
 * registry move commits. Replicas cannot be acquired or directly evicted. */
expert_host_staging_result expert_host_stager_mark_replica(
    expert_host_stager *stager, expert_residency_id id,
    uint64_t device_id);
/* Called by the promotion owner while registry eviction is in progress. */
expert_host_staging_result expert_host_stager_discard_replica(
    expert_host_stager *stager, expert_residency_id id);
expert_host_staging_result expert_host_stager_get_stats(
    expert_host_stager *stager, expert_host_staging_stats *stats);
expert_host_staging_result expert_host_stager_destroy(
    expert_host_stager *stager);

#ifdef __cplusplus
}
#endif

#endif
