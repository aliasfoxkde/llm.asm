#ifndef LLMA_HOT_ROW_CACHE_H
#define LLMA_HOT_ROW_CACHE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HOT_ROW_CACHE_OK = 0,
    HOT_ROW_CACHE_INVALID = 1,
    HOT_ROW_CACHE_BUSY = 2,
    HOT_ROW_CACHE_BACKEND = 3,
    HOT_ROW_CACHE_OVERFLOW = 4
} hot_row_cache_result;

typedef enum {
    HOT_ROW_CACHE_LRU = 1,
    HOT_ROW_CACHE_LFU = 2
} hot_row_cache_policy;

/* Upload returns only when the destination slot contains the complete row. */
typedef struct {
    void *context;
    int (*upload_row)(void *context, uint64_t device_id, size_t slot_index,
                      const void *row, size_t row_bytes);
    int (*invalidate_slot)(void *context, uint64_t device_id,
                           size_t slot_index);
} hot_row_cache_backend;

typedef struct {
    void *implementation;
} hot_row_cache;

typedef struct {
    uint64_t device_id;
    uint64_t key;
    uint64_t version;
    uint64_t generation;
    uint64_t lease_id;
    size_t slot_index;
} hot_row_cache_lease;

typedef struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t uploads;
    uint64_t upload_failures;
    uint64_t invalidation_failures;
    size_t slot_count;
    size_t lease_capacity;
    size_t resident_count;
    size_t in_flight_count;
} hot_row_cache_stats;

/* Cache operations are thread-safe. Initialize cache and leases to zero.
 * Backend callbacks run under its lock, complete uploads before returning,
 * and must not reenter the same cache. lease_capacity bounds concurrent
 * acquisitions; each lease_id is unique among active leases. A lease pins its
 * slot until released.
 * Destroy must be externally serialized against all other cache operations. */
hot_row_cache_result hot_row_cache_init(
    hot_row_cache *cache, const hot_row_cache_backend *backend,
    uint64_t device_id, size_t slot_count, size_t lease_capacity,
    size_t row_bytes,
    hot_row_cache_policy policy);
/* cache_hit is written only when acquire returns HOT_ROW_CACHE_OK. */
hot_row_cache_result hot_row_cache_acquire(
    hot_row_cache *cache, uint64_t key, uint64_t version, const void *row,
    size_t row_bytes, hot_row_cache_lease *lease, int *cache_hit);
hot_row_cache_result hot_row_cache_release(hot_row_cache *cache,
                                           hot_row_cache_lease *lease);
hot_row_cache_result hot_row_cache_get_stats(hot_row_cache *cache,
                                             hot_row_cache_stats *stats);
/* Destroy refuses in-flight leases; invalidation failures are retryable. */
hot_row_cache_result hot_row_cache_destroy(hot_row_cache *cache);

#ifdef __cplusplus
}
#endif

#endif
