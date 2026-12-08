#include "hot_row_cache.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t key;
    uint64_t version;
    uint64_t frequency;
    uint64_t last_used;
    uint64_t generation;
    size_t in_flight;
    size_t next_bucket;
    int valid;
} hot_row_cache_slot;

typedef struct {
    uint64_t id;
    uint64_t generation;
    size_t slot_index;
    size_t next_free;
} hot_row_cache_active_lease;

typedef struct {
    hot_row_cache_backend backend;
    uint64_t device_id;
    hot_row_cache_slot *slots;
    hot_row_cache_active_lease *leases;
    size_t *buckets;
    size_t slot_count;
    size_t lease_capacity;
    size_t free_lease_head;
    size_t bucket_count;
    size_t row_bytes;
    hot_row_cache_policy policy;
    uint64_t next_generation;
    uint64_t next_lease_id;
    uint64_t use_clock;
    hot_row_cache_stats stats;
    atomic_bool locked;
} hot_row_cache_impl;

static void lock_cache(hot_row_cache_impl *cache) {
    while (atomic_exchange_explicit(&cache->locked, 1, memory_order_acquire)) {
    }
}

static void unlock_cache(hot_row_cache_impl *cache) {
    atomic_store_explicit(&cache->locked, 0, memory_order_release);
}

static void increment_saturated(uint64_t *value) {
    if (*value != UINT64_MAX) ++*value;
}

static uint64_t mix64(uint64_t value) {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    value ^= value >> 31;
    return value;
}

static size_t bucket_for(const hot_row_cache_impl *cache, uint64_t key,
                         uint64_t version) {
    return (size_t)(mix64(key ^ mix64(version)) &
                    (uint64_t)(cache->bucket_count - 1));
}

static size_t find_slot(const hot_row_cache_impl *cache, uint64_t key,
                        uint64_t version) {
    size_t link = cache->buckets[bucket_for(cache, key, version)];
    while (link) {
        size_t index = link - 1;
        const hot_row_cache_slot *slot = &cache->slots[index];
        if (slot->valid && slot->key == key && slot->version == version)
            return index;
        link = slot->next_bucket;
    }
    return SIZE_MAX;
}

static void add_to_bucket(hot_row_cache_impl *cache, size_t index) {
    hot_row_cache_slot *slot = &cache->slots[index];
    size_t bucket = bucket_for(cache, slot->key, slot->version);
    slot->next_bucket = cache->buckets[bucket];
    cache->buckets[bucket] = index + 1;
}

static void remove_from_bucket(hot_row_cache_impl *cache, size_t index) {
    hot_row_cache_slot *slot = &cache->slots[index];
    size_t *link = &cache->buckets[bucket_for(cache, slot->key, slot->version)];
    while (*link) {
        size_t current = *link - 1;
        if (current == index) {
            *link = slot->next_bucket;
            slot->next_bucket = 0;
            return;
        }
        link = &cache->slots[current].next_bucket;
    }
}

static void touch_slot(hot_row_cache_impl *cache, hot_row_cache_slot *slot) {
    increment_saturated(&slot->frequency);
    if (cache->use_clock != UINT64_MAX) ++cache->use_clock;
    slot->last_used = cache->use_clock;
}

static size_t select_slot(const hot_row_cache_impl *cache) {
    size_t candidate = SIZE_MAX;
    size_t i;
    for (i = 0; i < cache->slot_count; ++i) {
        const hot_row_cache_slot *slot = &cache->slots[i];
        if (!slot->valid) return i;
        if (slot->in_flight) continue;
        if (candidate == SIZE_MAX) {
            candidate = i;
            continue;
        }
        const hot_row_cache_slot *best = &cache->slots[candidate];
        int precedes = cache->policy == HOT_ROW_CACHE_LFU
                           ? slot->frequency < best->frequency
                           : slot->last_used < best->last_used;
        if (precedes ||
            (cache->policy == HOT_ROW_CACHE_LFU &&
             slot->frequency == best->frequency &&
             slot->last_used < best->last_used))
            candidate = i;
    }
    return candidate;
}

static uint64_t issue_generation(hot_row_cache_impl *cache) {
    uint64_t generation = cache->next_generation++;
    if (!cache->next_generation) cache->next_generation = 1;
    if (!generation) {
        generation = cache->next_generation++;
        if (!cache->next_generation) cache->next_generation = 1;
    }
    return generation;
}

static uint64_t issue_lease_id(hot_row_cache_impl *cache) {
    uint64_t candidate = cache->next_lease_id;
    if (!candidate) return 0;
    cache->next_lease_id = candidate == UINT64_MAX ? 0 : candidate + 1;
    return candidate;
}

hot_row_cache_result hot_row_cache_init(
    hot_row_cache *cache, const hot_row_cache_backend *backend,
    uint64_t device_id, size_t slot_count, size_t lease_capacity,
    size_t row_bytes,
    hot_row_cache_policy policy) {
    hot_row_cache_impl *impl;
    size_t bucket_count = 1;
    if (!cache || cache->implementation || !backend || !backend->upload_row ||
        !backend->invalidate_slot || !slot_count || !lease_capacity ||
        !row_bytes ||
        slot_count > SIZE_MAX / sizeof(hot_row_cache_slot) ||
        lease_capacity > SIZE_MAX / sizeof(hot_row_cache_active_lease) ||
        policy < HOT_ROW_CACHE_LRU || policy > HOT_ROW_CACHE_LFU ||
        slot_count > SIZE_MAX / 2)
        return HOT_ROW_CACHE_INVALID;
    while (bucket_count < slot_count * 2) {
        if (bucket_count > SIZE_MAX / 2) return HOT_ROW_CACHE_OVERFLOW;
        bucket_count *= 2;
    }
    if (bucket_count > SIZE_MAX / sizeof(size_t))
        return HOT_ROW_CACHE_OVERFLOW;
    impl = calloc(1, sizeof(*impl));
    if (!impl) return HOT_ROW_CACHE_BACKEND;
    impl->slots = calloc(slot_count, sizeof(*impl->slots));
    impl->leases = calloc(lease_capacity, sizeof(*impl->leases));
    impl->buckets = calloc(bucket_count, sizeof(*impl->buckets));
    if (!impl->slots || !impl->leases || !impl->buckets) {
        free(impl->buckets);
        free(impl->leases);
        free(impl->slots);
        free(impl);
        return HOT_ROW_CACHE_BACKEND;
    }
    impl->backend = *backend;
    impl->device_id = device_id;
    impl->slot_count = slot_count;
    impl->lease_capacity = lease_capacity;
    impl->bucket_count = bucket_count;
    impl->row_bytes = row_bytes;
    impl->policy = policy;
    impl->next_generation = 1;
    impl->next_lease_id = 1;
    impl->free_lease_head = 0;
    for (size_t i = 0; i < lease_capacity; ++i)
        impl->leases[i].next_free =
            i + 1 < lease_capacity ? i + 1 : SIZE_MAX;
    impl->stats.slot_count = slot_count;
    impl->stats.lease_capacity = lease_capacity;
    atomic_init(&impl->locked, 0);
    cache->implementation = impl;
    return HOT_ROW_CACHE_OK;
}

hot_row_cache_result hot_row_cache_acquire(
    hot_row_cache *cache, uint64_t key, uint64_t version, const void *row,
    size_t row_bytes, hot_row_cache_lease *lease, int *cache_hit) {
    hot_row_cache_impl *impl;
    hot_row_cache_slot *slot;
    size_t index;
    size_t lease_index;
    uint64_t lease_id;
    int hit;
    if (!cache || !cache->implementation || !row || !lease || !cache_hit ||
        row_bytes != ((hot_row_cache_impl *)cache->implementation)->row_bytes ||
        lease->generation || lease->lease_id)
        return HOT_ROW_CACHE_INVALID;
    impl = cache->implementation;
    lock_cache(impl);
    if (impl->free_lease_head == SIZE_MAX) {
        unlock_cache(impl);
        return HOT_ROW_CACHE_BUSY;
    }
    index = find_slot(impl, key, version);
    hit = index != SIZE_MAX;
    if (!hit) {
        increment_saturated(&impl->stats.misses);
        index = select_slot(impl);
        if (index == SIZE_MAX) {
            unlock_cache(impl);
            return HOT_ROW_CACHE_BUSY;
        }
        slot = &impl->slots[index];
        if (slot->valid) {
            if (impl->backend.invalidate_slot(impl->backend.context,
                                              impl->device_id, index) != 0) {
                increment_saturated(&impl->stats.invalidation_failures);
                unlock_cache(impl);
                return HOT_ROW_CACHE_BACKEND;
            }
            remove_from_bucket(impl, index);
            slot->valid = 0;
            --impl->stats.resident_count;
            increment_saturated(&impl->stats.evictions);
        }
        if (impl->backend.upload_row(impl->backend.context, impl->device_id,
                                     index, row, row_bytes) != 0) {
            increment_saturated(&impl->stats.upload_failures);
            unlock_cache(impl);
            return HOT_ROW_CACHE_BACKEND;
        }
        slot->key = key;
        slot->version = version;
        slot->frequency = 0;
        slot->last_used = 0;
        slot->generation = issue_generation(impl);
        slot->in_flight = 0;
        slot->valid = 1;
        slot->next_bucket = 0;
        add_to_bucket(impl, index);
        ++impl->stats.resident_count;
        increment_saturated(&impl->stats.uploads);
    } else {
        slot = &impl->slots[index];
        increment_saturated(&impl->stats.hits);
    }
    slot = &impl->slots[index];
    if (slot->in_flight == SIZE_MAX) {
        unlock_cache(impl);
        return HOT_ROW_CACHE_OVERFLOW;
    }
    lease_id = issue_lease_id(impl);
    if (!lease_id) {
        unlock_cache(impl);
        return HOT_ROW_CACHE_OVERFLOW;
    }
    lease_index = impl->free_lease_head;
    impl->free_lease_head = impl->leases[lease_index].next_free;
    ++slot->in_flight;
    impl->leases[lease_index].id = lease_id;
    impl->leases[lease_index].generation = slot->generation;
    impl->leases[lease_index].slot_index = index;
    impl->leases[lease_index].next_free = SIZE_MAX;
    touch_slot(impl, slot);
    lease->device_id = impl->device_id;
    lease->key = key;
    lease->version = version;
    lease->generation = slot->generation;
    lease->lease_id = lease_id;
    lease->slot_index = index;
    *cache_hit = hit;
    unlock_cache(impl);
    return HOT_ROW_CACHE_OK;
}

hot_row_cache_result hot_row_cache_release(hot_row_cache *cache,
                                           hot_row_cache_lease *lease) {
    hot_row_cache_impl *impl;
    hot_row_cache_slot *slot;
    size_t lease_index;
    if (!cache || !cache->implementation || !lease || !lease->generation ||
        !lease->lease_id)
        return HOT_ROW_CACHE_INVALID;
    impl = cache->implementation;
    lock_cache(impl);
    if (lease->device_id != impl->device_id ||
        lease->slot_index >= impl->slot_count) {
        unlock_cache(impl);
        return HOT_ROW_CACHE_INVALID;
    }
    for (lease_index = 0; lease_index < impl->lease_capacity; ++lease_index) {
        if (impl->leases[lease_index].id == lease->lease_id) break;
    }
    if (lease_index == impl->lease_capacity ||
        impl->leases[lease_index].generation != lease->generation ||
        impl->leases[lease_index].slot_index != lease->slot_index) {
        unlock_cache(impl);
        return HOT_ROW_CACHE_INVALID;
    }
    slot = &impl->slots[lease->slot_index];
    if (!slot->valid || slot->generation != lease->generation ||
        slot->key != lease->key || slot->version != lease->version ||
        !slot->in_flight) {
        unlock_cache(impl);
        return HOT_ROW_CACHE_INVALID;
    }
    --slot->in_flight;
    memset(&impl->leases[lease_index], 0, sizeof(impl->leases[lease_index]));
    impl->leases[lease_index].next_free = impl->free_lease_head;
    impl->free_lease_head = lease_index;
    memset(lease, 0, sizeof(*lease));
    unlock_cache(impl);
    return HOT_ROW_CACHE_OK;
}

hot_row_cache_result hot_row_cache_get_stats(hot_row_cache *cache,
                                             hot_row_cache_stats *stats) {
    hot_row_cache_impl *impl;
    size_t i;
    if (!cache || !cache->implementation || !stats)
        return HOT_ROW_CACHE_INVALID;
    impl = cache->implementation;
    lock_cache(impl);
    *stats = impl->stats;
    stats->in_flight_count = 0;
    for (i = 0; i < impl->slot_count; ++i) {
        if (impl->slots[i].in_flight >
            SIZE_MAX - stats->in_flight_count) {
            stats->in_flight_count = SIZE_MAX;
            break;
        }
        stats->in_flight_count += impl->slots[i].in_flight;
    }
    unlock_cache(impl);
    return HOT_ROW_CACHE_OK;
}

hot_row_cache_result hot_row_cache_destroy(hot_row_cache *cache) {
    hot_row_cache_impl *impl;
    size_t i;
    if (!cache || !cache->implementation) return HOT_ROW_CACHE_INVALID;
    impl = cache->implementation;
    lock_cache(impl);
    for (i = 0; i < impl->slot_count; ++i) {
        hot_row_cache_slot *slot = &impl->slots[i];
        if (slot->in_flight) {
            unlock_cache(impl);
            return HOT_ROW_CACHE_BUSY;
        }
    }
    for (i = 0; i < impl->slot_count; ++i) {
        hot_row_cache_slot *slot = &impl->slots[i];
        if (!slot->valid) continue;
        if (impl->backend.invalidate_slot(impl->backend.context,
                                          impl->device_id, i) != 0) {
            increment_saturated(&impl->stats.invalidation_failures);
            unlock_cache(impl);
            return HOT_ROW_CACHE_BACKEND;
        }
        remove_from_bucket(impl, i);
        slot->valid = 0;
        --impl->stats.resident_count;
    }
    cache->implementation = NULL;
    unlock_cache(impl);
    free(impl->buckets);
    free(impl->leases);
    free(impl->slots);
    free(impl);
    return HOT_ROW_CACHE_OK;
}
