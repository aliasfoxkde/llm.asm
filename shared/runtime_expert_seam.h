#ifndef LLMA_RUNTIME_EXPERT_SEAM_H
#define LLMA_RUNTIME_EXPERT_SEAM_H

#include "expert_residency.h"
#include "hot_row_cache.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RUNTIME_EXPERT_SEAM_OK = 0,
    RUNTIME_EXPERT_SEAM_INVALID = 1,
    RUNTIME_EXPERT_SEAM_STATE = 2,
    RUNTIME_EXPERT_SEAM_BUSY = 3,
    RUNTIME_EXPERT_SEAM_BACKEND = 4,
    RUNTIME_EXPERT_SEAM_CAPACITY = 5,
    RUNTIME_EXPERT_SEAM_FAULT = 6
} runtime_expert_seam_result;

typedef struct {
    size_t expert_capacity;
    size_t lease_capacity;
    size_t slot_count;
    size_t row_bytes;
    hot_row_cache_policy policy;
} runtime_expert_seam_config;

typedef struct {
    void *implementation;
} runtime_expert_seam;

typedef struct {
    expert_residency_id expert_id;
    uint64_t row_key;
    uint64_t row_version;
    uint64_t seam_lease_id;
    expert_residency_lease residency;
    hot_row_cache_lease cache;
    int cache_hit;
    int cancelled;
} runtime_expert_seam_lease;

typedef struct {
    uint64_t lookups;
    uint64_t hits;
    uint64_t misses;
    uint64_t faults;
    uint64_t cancellations;
    uint64_t rollbacks;
    size_t active_leases;
} runtime_expert_seam_stats;

/* Initialize the seam. The backend is owned by the caller and must outlive
 * the seam. fault_device_id, when nonzero, causes all subsequent lookups to
 * fail with RUNTIME_EXPERT_SEAM_FAULT and roll back in-flight leases. */
runtime_expert_seam_result runtime_expert_seam_init(
    runtime_expert_seam *seam,
    const runtime_expert_seam_config *config,
    const hot_row_cache_backend *backend,
    uint64_t device_id);

/* Register an expert in the residency registry. The seam does not own weights. */
runtime_expert_seam_result runtime_expert_seam_register_expert(
    runtime_expert_seam *seam,
    const expert_residency_descriptor *descriptor);

/* Begin loading an expert into the specified tier. The caller must load the
 * weights and then call finish_load. */
runtime_expert_seam_result runtime_expert_seam_begin_load(
    runtime_expert_seam *seam,
    expert_residency_id expert_id,
    expert_residency_tier target_tier,
    uint64_t target_device_id);

/* Finish loading an expert. On success, the expert moves to READY state.
 * On failure, the expert moves to FAILED state at cold backing. */
runtime_expert_seam_result runtime_expert_seam_finish_load(
    runtime_expert_seam *seam,
    expert_residency_id expert_id,
    int success);

/* Look up a row for an expert. Acquires a residency lease, then a cache lease.
 * Both leases are held until release. On cache miss, the backend upload_row
 * callback is invoked. On fault injection, all in-flight leases are rolled
 * back and the result is RUNTIME_EXPERT_SEAM_FAULT. */
runtime_expert_seam_result runtime_expert_seam_lookup(
    runtime_expert_seam *seam,
    expert_residency_id expert_id,
    uint64_t row_key,
    uint64_t row_version,
    const void *row_data,
    runtime_expert_seam_lease *lease);

/* Release a seam lease. Releases the cache lease first, then the residency
 * lease. If the lease was cancelled, the residency lease is released without
 * cache release (the cache lease was already cleaned up during cancellation). */
runtime_expert_seam_result runtime_expert_seam_release(
    runtime_expert_seam *seam,
    runtime_expert_seam_lease *lease);

/* Cancel a specific in-flight lookup by seam_lease_id. The cache lease is
 * released immediately; the residency lease is marked for release on the
 * next release call. Returns RUNTIME_EXPERT_SEAM_OK if the lease was found
 * and cancelled, RUNTIME_EXPERT_SEAM_STATE if not found. */
runtime_expert_seam_result runtime_expert_seam_cancel(
    runtime_expert_seam *seam,
    uint64_t seam_lease_id);

/* Inject a device-loss fault. All in-flight leases are rolled back: cache
 * leases are released, residency leases are released, and the residency
 * registry records the failure. Returns the number of rolled-back leases. */
runtime_expert_seam_result runtime_expert_seam_inject_fault(
    runtime_expert_seam *seam,
    size_t *rolled_back);

/* Get seam statistics. */
runtime_expert_seam_result runtime_expert_seam_get_stats(
    runtime_expert_seam *seam,
    runtime_expert_seam_stats *stats);

/* Destroy the seam. Refuses if any leases are in-flight. */
runtime_expert_seam_result runtime_expert_seam_destroy(
    runtime_expert_seam *seam);

#ifdef __cplusplus
}
#endif

#endif
