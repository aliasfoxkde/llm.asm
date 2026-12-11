#define _POSIX_C_SOURCE 200809L

#include "../shared/hot_row_cache.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint8_t rows[4][8];
    size_t uploads;
    size_t invalidations;
    int fail_upload;
    int fail_invalidation;
} fake_device;

static int fake_upload(void *context, uint64_t device_id, size_t slot_index,
                       const void *row, size_t row_bytes) {
    fake_device *device = context;
    if (device_id != 7 || slot_index >= 4 || row_bytes > sizeof(device->rows[0]) ||
        device->fail_upload)
        return -1;
    memcpy(device->rows[slot_index], row, row_bytes);
    ++device->uploads;
    return 0;
}

static int fake_invalidate(void *context, uint64_t device_id,
                           size_t slot_index) {
    fake_device *device = context;
    if (device_id != 7 || slot_index >= 4 || device->fail_invalidation)
        return -1;
    memset(device->rows[slot_index], 0, sizeof(device->rows[slot_index]));
    ++device->invalidations;
    return 0;
}

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static uint64_t mix64(uint64_t value) {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    value ^= value >> 31;
    return value;
}

static size_t bucket_for_test(uint64_t key, uint64_t version,
                              size_t bucket_count) {
    return (size_t)(mix64(key ^ mix64(version)) & (bucket_count - 1));
}

static int test_collision_version_and_stale_lease(void) {
    fake_device device = {0};
    hot_row_cache_backend backend = {&device, fake_upload, fake_invalidate};
    hot_row_cache cache = {0};
    hot_row_cache_lease first = {0};
    hot_row_cache_lease duplicate = {0};
    hot_row_cache_lease second = {0};
    hot_row_cache_lease stale;
    hot_row_cache_stats stats;
    uint8_t row_a[4] = {1, 2, 3, 4};
    uint8_t row_b[4] = {5, 6, 7, 8};
    uint64_t key_a;
    uint64_t key_b = 0;
    uint64_t candidate;
    int hit = -1;

    for (key_a = 0; key_a < 1000; ++key_a) {
        for (candidate = key_a + 1; candidate < 1000; ++candidate) {
            if (bucket_for_test(key_a, 1, 4) ==
                bucket_for_test(candidate, 1, 4)) {
                key_b = candidate;
                goto found_collision;
            }
        }
    }
    return fail("find distinct keys with a hash-bucket collision");

found_collision:
    if (hot_row_cache_init(&cache, &backend, 7, 2, 16, sizeof(row_a),
                           HOT_ROW_CACHE_LRU) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, key_a, 1, row_a, sizeof(row_a), &first,
                              &hit) != HOT_ROW_CACHE_OK ||
        hit != 0 ||
        hot_row_cache_acquire(&cache, key_b, 1, row_b, sizeof(row_b), &second,
                              &hit) != HOT_ROW_CACHE_OK ||
        hit != 0 || first.slot_index == second.slot_index ||
        memcmp(device.rows[first.slot_index], row_a, sizeof(row_a)) != 0 ||
        memcmp(device.rows[second.slot_index], row_b, sizeof(row_b)) != 0)
        return fail("keep colliding full keys in separate cache slots");
    if (hot_row_cache_release(&cache, &first) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, key_a, 1, row_b, sizeof(row_b),
                              &duplicate, &hit) != HOT_ROW_CACHE_OK ||
        hit != 1 || duplicate.slot_index != first.slot_index)
        return fail("hit on exact key and version despite a hash collision");
    stale = duplicate;
    if (hot_row_cache_release(&cache, &duplicate) != HOT_ROW_CACHE_OK ||
        hot_row_cache_release(&cache, &stale) != HOT_ROW_CACHE_INVALID ||
        hot_row_cache_release(&cache, &second) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, key_a, 2, row_b, sizeof(row_b), &first,
                              &hit) != HOT_ROW_CACHE_OK ||
        hit != 0)
        return fail("reject stale leases and treat changed version as a miss");
    if (hot_row_cache_release(&cache, &first) != HOT_ROW_CACHE_OK ||
        hot_row_cache_get_stats(&cache, &stats) != HOT_ROW_CACHE_OK ||
        stats.hits != 1 || stats.misses != 3 || stats.uploads != 3 ||
        hot_row_cache_destroy(&cache) != HOT_ROW_CACHE_OK)
        return fail("report collision, version and access statistics");
    return 0;
}

static int test_busy_eviction_and_retry(void) {
    fake_device device = {0};
    hot_row_cache_backend backend = {&device, fake_upload, fake_invalidate};
    hot_row_cache cache = {0};
    hot_row_cache_lease lease = {0};
    hot_row_cache_lease next = {0};
    hot_row_cache_stats stats;
    uint8_t row_a[4] = {9, 8, 7, 6};
    uint8_t row_b[4] = {1, 3, 5, 7};
    int hit;

    if (hot_row_cache_init(&cache, &backend, 7, 1, 16, sizeof(row_a),
                           HOT_ROW_CACHE_LRU) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 10, 1, row_a, sizeof(row_a), &lease,
                              &hit) != HOT_ROW_CACHE_OK ||
        hot_row_cache_destroy(&cache) != HOT_ROW_CACHE_BUSY ||
        hot_row_cache_acquire(&cache, 11, 1, row_b, sizeof(row_b), &next,
                              &hit) != HOT_ROW_CACHE_BUSY ||
        hot_row_cache_get_stats(&cache, &stats) != HOT_ROW_CACHE_OK ||
        stats.misses != 2 || stats.in_flight_count != 1 ||
        hot_row_cache_release(&cache, &lease) != HOT_ROW_CACHE_OK)
        return fail("protect an in-flight slot from eviction");
    device.fail_invalidation = 1;
    if (hot_row_cache_acquire(&cache, 11, 1, row_b, sizeof(row_b), &next,
                              &hit) != HOT_ROW_CACHE_BACKEND ||
        hot_row_cache_get_stats(&cache, &stats) != HOT_ROW_CACHE_OK ||
        stats.resident_count != 1 || stats.invalidation_failures != 1)
        return fail("retain the resident row when invalidation fails");
    device.fail_invalidation = 0;
    device.fail_upload = 1;
    if (hot_row_cache_acquire(&cache, 11, 1, row_b, sizeof(row_b), &next,
                              &hit) != HOT_ROW_CACHE_BACKEND ||
        hot_row_cache_get_stats(&cache, &stats) != HOT_ROW_CACHE_OK ||
        stats.resident_count != 0 || stats.upload_failures != 1)
        return fail("do not publish a row after upload failure");
    device.fail_upload = 0;
    if (hot_row_cache_acquire(&cache, 11, 1, row_b, sizeof(row_b), &next,
                              &hit) != HOT_ROW_CACHE_OK ||
        memcmp(device.rows[next.slot_index], row_b, sizeof(row_b)) != 0 ||
        hot_row_cache_release(&cache, &next) != HOT_ROW_CACHE_OK ||
        hot_row_cache_get_stats(&cache, &stats) != HOT_ROW_CACHE_OK ||
        stats.evictions != 1 || stats.uploads != 2 ||
        hot_row_cache_destroy(&cache) != HOT_ROW_CACHE_OK)
        return fail("recover after upload failure and evict cleanly");
    return 0;
}

static int run_eviction_policy(hot_row_cache_policy policy,
                               int expect_row_a_evicted) {
    fake_device device = {0};
    hot_row_cache_backend backend = {&device, fake_upload, fake_invalidate};
    hot_row_cache cache = {0};
    hot_row_cache_lease leases[3] = {{0}};
    uint8_t row_a[4] = {0xa1, 0xa2, 0xa3, 0xa4};
    uint8_t row_b[4] = {0xb1, 0xb2, 0xb3, 0xb4};
    uint8_t row_c[4] = {0xc1, 0xc2, 0xc3, 0xc4};
    size_t slot_a;
    size_t slot_b;
    int hit;
    unsigned int i;

    if (hot_row_cache_init(&cache, &backend, 7, 2, 16, sizeof(row_a), policy) !=
        HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 1, 1, row_a, sizeof(row_a), &leases[0],
                              &hit) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 2, 1, row_b, sizeof(row_b), &leases[1],
                              &hit) != HOT_ROW_CACHE_OK)
        return fail("initialize eviction policy and fill cache");
    slot_a = leases[0].slot_index;
    slot_b = leases[1].slot_index;
    if (hot_row_cache_release(&cache, &leases[0]) != HOT_ROW_CACHE_OK ||
        hot_row_cache_release(&cache, &leases[1]) != HOT_ROW_CACHE_OK)
        return fail("release initial eviction-policy leases");
    for (i = 0; i < 3; ++i) {
        if (hot_row_cache_acquire(&cache, 1, 1, row_a, sizeof(row_a),
                                  &leases[0], &hit) != HOT_ROW_CACHE_OK ||
            !hit ||
            hot_row_cache_release(&cache, &leases[0]) != HOT_ROW_CACHE_OK)
            return fail("record frequency and recency for first row");
    }
    if (hot_row_cache_acquire(&cache, 2, 1, row_b, sizeof(row_b), &leases[0],
                              &hit) != HOT_ROW_CACHE_OK ||
        !hit ||
        hot_row_cache_release(&cache, &leases[0]) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 3, 1, row_c, sizeof(row_c), &leases[2],
                              &hit) != HOT_ROW_CACHE_OK ||
        hit)
        return fail("insert into a full cache using the selected policy");
    if ((memcmp(device.rows[slot_a], row_a, sizeof(row_a)) == 0) !=
            !expect_row_a_evicted ||
        (memcmp(device.rows[slot_b], row_b, sizeof(row_b)) == 0) !=
            expect_row_a_evicted)
        return fail("evict expected row for selected LRU/LFU policy");
    if (hot_row_cache_release(&cache, &leases[2]) != HOT_ROW_CACHE_OK ||
        hot_row_cache_destroy(&cache) != HOT_ROW_CACHE_OK)
        return fail("release eviction result and destroy cache");
    return 0;
}

typedef struct {
    hot_row_cache *cache;
    const uint8_t *row;
    int result;
    int hit;
} thread_request;

static void *concurrent_acquire(void *argument) {
    thread_request *request = argument;
    hot_row_cache_lease lease = {0};
    request->result = hot_row_cache_acquire(
        request->cache, 0x1234, 9, request->row, 4, &lease, &request->hit);
    if (request->result == HOT_ROW_CACHE_OK)
        request->result = hot_row_cache_release(request->cache, &lease);
    return NULL;
}

static int test_concurrent_same_key(void) {
    enum { THREAD_COUNT = 8 };
    fake_device device = {0};
    hot_row_cache_backend backend = {&device, fake_upload, fake_invalidate};
    hot_row_cache cache = {0};
    pthread_t threads[THREAD_COUNT];
    thread_request requests[THREAD_COUNT];
    hot_row_cache_stats stats;
    uint8_t row[4] = {0x12, 0x34, 0x56, 0x78};
    size_t i;

    if (hot_row_cache_init(&cache, &backend, 7, 2, 16, sizeof(row),
                           HOT_ROW_CACHE_LRU) != HOT_ROW_CACHE_OK)
        return fail("initialize cache for concurrent access");
    for (i = 0; i < THREAD_COUNT; ++i) {
        requests[i] = (thread_request){&cache, row, HOT_ROW_CACHE_INVALID, -1};
        if (pthread_create(&threads[i], NULL, concurrent_acquire,
                           &requests[i]) != 0)
            return fail("start concurrent cache caller");
    }
    for (i = 0; i < THREAD_COUNT; ++i) {
        if (pthread_join(threads[i], NULL) != 0 ||
            requests[i].result != HOT_ROW_CACHE_OK)
            return fail("join concurrent cache caller");
    }
    if (hot_row_cache_get_stats(&cache, &stats) != HOT_ROW_CACHE_OK ||
        stats.hits != THREAD_COUNT - 1 || stats.misses != 1 ||
        stats.uploads != 1 || stats.in_flight_count != 0 ||
        hot_row_cache_destroy(&cache) != HOT_ROW_CACHE_OK)
        return fail("serialize same-key concurrent misses into one upload");
    return 0;
}

static int test_destroy_retry_after_invalidation_failure(void) {
    fake_device device = {0};
    hot_row_cache_backend backend = {&device, fake_upload, fake_invalidate};
    hot_row_cache cache = {0};
    hot_row_cache_lease lease = {0};
    hot_row_cache_stats stats;
    uint8_t row[4] = {2, 4, 6, 8};
    int hit;

    if (hot_row_cache_init(&cache, &backend, 7, 1, 16, sizeof(row),
                           HOT_ROW_CACHE_LRU) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 91, 3, row, sizeof(row), &lease, &hit) !=
            HOT_ROW_CACHE_OK ||
        hot_row_cache_release(&cache, &lease) != HOT_ROW_CACHE_OK)
        return fail("initialize cache for retryable destroy");
    device.fail_invalidation = 1;
    if (hot_row_cache_destroy(&cache) != HOT_ROW_CACHE_BACKEND ||
        !cache.implementation ||
        hot_row_cache_get_stats(&cache, &stats) != HOT_ROW_CACHE_OK ||
        stats.resident_count != 1 || stats.invalidation_failures != 1)
        return fail("retain cache state after destroy invalidation failure");
    device.fail_invalidation = 0;
    if (hot_row_cache_destroy(&cache) != HOT_ROW_CACHE_OK ||
        cache.implementation || device.invalidations != 1)
        return fail("retry cache destroy after backend recovery");
    return 0;
}

static int test_duplicate_lease_cannot_release_sibling_reference(void) {
    fake_device device = {0};
    hot_row_cache_backend backend = {&device, fake_upload, fake_invalidate};
    hot_row_cache cache = {0};
    hot_row_cache_lease first = {0};
    hot_row_cache_lease second = {0};
    hot_row_cache_lease copied;
    hot_row_cache_lease excess = {0};
    hot_row_cache_lease replacement = {0};
    hot_row_cache_stats stats;
    uint8_t row_a[4] = {1, 4, 9, 16};
    uint8_t row_b[4] = {2, 8, 18, 32};
    int hit;

    if (hot_row_cache_init(&cache, &backend, 7, 1, 2, sizeof(row_a),
                           HOT_ROW_CACHE_LRU) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 31, 1, row_a, sizeof(row_a), &first,
                              &hit) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 31, 1, row_a, sizeof(row_a), &second,
                              &hit) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 31, 1, row_a, sizeof(row_a), &excess,
                              &hit) != HOT_ROW_CACHE_BUSY)
        return fail("acquire two independent references to one row");
    copied = first;
    if (hot_row_cache_release(&cache, &first) != HOT_ROW_CACHE_OK ||
        hot_row_cache_release(&cache, &copied) != HOT_ROW_CACHE_INVALID ||
        hot_row_cache_get_stats(&cache, &stats) != HOT_ROW_CACHE_OK ||
        stats.in_flight_count != 1 || stats.lease_capacity != 2 ||
        hot_row_cache_acquire(&cache, 32, 1, row_b, sizeof(row_b),
                              &replacement, &hit) != HOT_ROW_CACHE_BUSY)
        return fail("reject copied lease without releasing sibling reference");
    if (hot_row_cache_release(&cache, &second) != HOT_ROW_CACHE_OK ||
        hot_row_cache_acquire(&cache, 32, 1, row_b, sizeof(row_b),
                              &replacement, &hit) != HOT_ROW_CACHE_OK ||
        hot_row_cache_release(&cache, &replacement) != HOT_ROW_CACHE_OK ||
        hot_row_cache_destroy(&cache) != HOT_ROW_CACHE_OK)
        return fail("release the final reference before allowing eviction");
    return 0;
}

int main(void) {
    if (test_collision_version_and_stale_lease() ||
        test_busy_eviction_and_retry() ||
        run_eviction_policy(HOT_ROW_CACHE_LRU, 1) ||
        run_eviction_policy(HOT_ROW_CACHE_LFU, 0) ||
        test_concurrent_same_key() ||
        test_destroy_retry_after_invalidation_failure() ||
        test_duplicate_lease_cannot_release_sibling_reference())
        return 1;
    puts("Per-device hot-row cache contract: PASS");
    return 0;
}
