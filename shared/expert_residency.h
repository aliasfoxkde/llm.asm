#ifndef LLMA_EXPERT_RESIDENCY_H
#define LLMA_EXPERT_RESIDENCY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EXPERT_RESIDENCY_OK = 0,
    EXPERT_RESIDENCY_INVALID = 1,
    EXPERT_RESIDENCY_STATE = 2,
    EXPERT_RESIDENCY_BUSY = 3,
    EXPERT_RESIDENCY_CAPACITY = 4,
    EXPERT_RESIDENCY_OVERFLOW = 5,
    EXPERT_RESIDENCY_MEMORY = 6
} expert_residency_result;

typedef enum {
    EXPERT_RESIDENCY_COLD_FILE = 1,
    EXPERT_RESIDENCY_HOST_RAM = 2,
    /* Device IDs are opaque; ID zero is valid when this tier is selected. */
    EXPERT_RESIDENCY_GPU_VRAM = 3
} expert_residency_tier;

typedef enum {
    EXPERT_RESIDENCY_COLD = 1,
    EXPERT_RESIDENCY_LOADING = 2,
    EXPERT_RESIDENCY_READY = 3,
    EXPERT_RESIDENCY_EVICTING = 4,
    EXPERT_RESIDENCY_FAILED = 5,
    EXPERT_RESIDENCY_MOVING = 6
} expert_residency_state;

typedef struct {
    uint64_t model_id;
    uint32_t layer_index;
    uint32_t expert_index;
} expert_residency_id;

typedef struct {
    expert_residency_id id;
    size_t byte_size;
    /* Opaque source quantization/type ID; this module does not decode weights. */
    uint32_t quant_type;
    /* Caller-defined policy value; this metadata layer does not select victims. */
    uint32_t eviction_priority;
} expert_residency_descriptor;

typedef struct {
    void *implementation;
} expert_residency_registry;

typedef struct {
    expert_residency_id id;
    uint64_t generation;
    uint64_t lease_id;
} expert_residency_lease;

typedef struct {
    expert_residency_descriptor descriptor;
    expert_residency_tier tier;
    expert_residency_tier target_tier;
    uint64_t device_id;
    uint64_t target_device_id;
    uint64_t generation;
    size_t in_flight_references;
    expert_residency_state state;
} expert_residency_snapshot;

/* Operations are thread-safe. Initialize the registry and leases to zero.
 * Capacity bounds registered experts and concurrently active leases. The
 * registry tracks metadata only; callers own weights, transfers and cleanup.
 * Destroy must be externally serialized against every other operation. */
expert_residency_result expert_residency_init(
    expert_residency_registry *registry, size_t expert_capacity,
    size_t lease_capacity);
expert_residency_result expert_residency_register(
    expert_residency_registry *registry,
    const expert_residency_descriptor *descriptor);
expert_residency_result expert_residency_begin_load(
    expert_residency_registry *registry, expert_residency_id id,
    expert_residency_tier target_tier, uint64_t target_device_id);
/* On failure, the owner must clean any partial target allocation before
 * reporting failure. The registry then records FAILED at cold backing. */
expert_residency_result expert_residency_finish_load(
    expert_residency_registry *registry, expert_residency_id id, int success);
expert_residency_result expert_residency_begin_move(
    expert_residency_registry *registry, expert_residency_id id,
    expert_residency_tier target_tier, uint64_t target_device_id);
expert_residency_result expert_residency_finish_move(
    expert_residency_registry *registry, expert_residency_id id, int success);
expert_residency_result expert_residency_acquire(
    expert_residency_registry *registry, expert_residency_id id,
    expert_residency_lease *lease);
expert_residency_result expert_residency_release(
    expert_residency_registry *registry, expert_residency_lease *lease);
expert_residency_result expert_residency_begin_evict(
    expert_residency_registry *registry, expert_residency_id id);
/* Success means the owner has released the resident allocation. Failure
 * preserves the old tier/device and restores READY. */
expert_residency_result expert_residency_finish_evict(
    expert_residency_registry *registry, expert_residency_id id, int success);
expert_residency_result expert_residency_set_priority(
    expert_residency_registry *registry, expert_residency_id id,
    uint32_t eviction_priority);
expert_residency_result expert_residency_get_snapshot(
    expert_residency_registry *registry, expert_residency_id id,
    expert_residency_snapshot *snapshot);
expert_residency_result expert_residency_destroy(
    expert_residency_registry *registry);

#ifdef __cplusplus
}
#endif

#endif
