#define _POSIX_C_SOURCE 200112L

#include "../shared/pinned_staging_pool.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t allocations;
    size_t registrations;
    size_t unregistrations;
    size_t frees;
    int fail_registration;
    int fail_unregistration;
} fake_backend_state;

static void *fake_allocate(void *context, size_t size, size_t alignment) {
    fake_backend_state *state = context;
    void *address = NULL;
    if (posix_memalign(&address, alignment, size) != 0) return NULL;
    ++state->allocations;
    return address;
}

static int fake_register(void *context, void *address, size_t size) {
    fake_backend_state *state = context;
    (void)address;
    (void)size;
    if (state->fail_registration) return -1;
    ++state->registrations;
    return 0;
}

static int fake_unregister(void *context, void *address) {
    fake_backend_state *state = context;
    (void)address;
    if (state->fail_unregistration) return -1;
    ++state->unregistrations;
    return 0;
}

static void fake_deallocate(void *context, void *address) {
    fake_backend_state *state = context;
    ++state->frees;
    free(address);
}

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static int test_reuse_cap_and_peak(void) {
    fake_backend_state state = {0};
    pinned_staging_backend backend = {&state, fake_allocate, fake_register,
                                      fake_unregister, fake_deallocate};
    pinned_staging_pool pool = {0};
    pinned_staging_lease first = {0};
    pinned_staging_lease reused = {0};
    pinned_staging_lease stale = {0};
    pinned_staging_lease second = {0};
    void *first_address;

    if (pinned_staging_pool_init(&pool, &backend, 1024, 2, 256) !=
        PINNED_STAGING_OK)
        return fail("initialize bounded fake registration pool");
    if (pinned_staging_acquire(&pool, 300, &first) != PINNED_STAGING_OK ||
        first.size != 300 || pool.pinned_bytes != 512 ||
        pool.peak_pinned_bytes != 512)
        return fail("allocate and register aligned staging slot");
    first_address = first.address;
    stale = first;
    if (pinned_staging_release(&pool, &first) != PINNED_STAGING_OK ||
        pinned_staging_acquire(&pool, 256, &reused) != PINNED_STAGING_OK ||
        reused.address != first_address || state.allocations != 1 ||
        state.registrations != 1 ||
        pinned_staging_release(&pool, &stale) != PINNED_STAGING_INVALID)
        return fail("reuse a registered staging slot without repinning");
    if (pinned_staging_acquire(&pool, 600, &second) != PINNED_STAGING_CAPACITY)
        return fail("reject allocation beyond pinned-byte budget");
    if (pinned_staging_pool_destroy(&pool) != PINNED_STAGING_BUSY)
        return fail("refuse pool destruction with an active lease");
    if (pinned_staging_release(&pool, &reused) != PINNED_STAGING_OK ||
        pinned_staging_pool_destroy(&pool) != PINNED_STAGING_OK ||
        state.unregistrations != 1 || state.frees != 1)
        return fail("unregister and free pooled memory at destroy");
    return 0;
}

static int test_registration_and_cleanup_failures(void) {
    fake_backend_state state = {0};
    pinned_staging_backend backend = {&state, fake_allocate, fake_register,
                                      fake_unregister, fake_deallocate};
    pinned_staging_pool pool = {0};
    pinned_staging_lease lease = {0};

    if (pinned_staging_pool_init(&pool, &backend, 512, 1, 256) !=
        PINNED_STAGING_OK)
        return fail("initialize registration failure pool");
    state.fail_registration = 1;
    if (pinned_staging_acquire(&pool, 257, &lease) != PINNED_STAGING_BACKEND ||
        pool.pinned_bytes != 0 || pool.peak_pinned_bytes != 0 ||
        state.frees != 1)
        return fail("clean up allocation after registration failure");
    state.fail_registration = 0;
    if (pinned_staging_acquire(&pool, 257, &lease) != PINNED_STAGING_OK)
        return fail("recover after a failed registration");
    if (pinned_staging_release(&pool, &lease) != PINNED_STAGING_OK)
        return fail("release before injected unregister failure");
    state.fail_unregistration = 1;
    if (pinned_staging_pool_destroy(&pool) != PINNED_STAGING_BACKEND ||
        pool.pinned_bytes != 512 || !pool.slots[0].registered)
        return fail("retain registered allocation after unregistration failure");
    state.fail_unregistration = 0;
    if (pinned_staging_pool_destroy(&pool) != PINNED_STAGING_OK ||
        state.registrations != 1 || state.unregistrations != 1 ||
        state.frees != 2)
        return fail("retry cleanup after unregistration failure");
    return 0;
}

int main(void) {
    if (test_reuse_cap_and_peak() || test_registration_and_cleanup_failures())
        return 1;
    puts("Pinned staging pool backend contract: PASS");
    return 0;
}
