#include "../shared/runtime_expert_seam.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

/* Fake backend: in-memory slot array. */
#define FAKE_SLOTS 8
#define FAKE_ROW_BYTES 64

typedef struct {
    uint8_t slots[FAKE_SLOTS][FAKE_ROW_BYTES];
    int slot_valid[FAKE_SLOTS];
    int upload_fail;
    int invalidate_fail;
} fake_backend_ctx;

static int fake_upload(void *context, uint64_t device_id, size_t slot_index,
                       const void *row, size_t row_bytes) {
    fake_backend_ctx *ctx = (fake_backend_ctx *)context;
    (void)device_id;
    if (ctx->upload_fail) return 1;
    if (slot_index >= FAKE_SLOTS || row_bytes > FAKE_ROW_BYTES) return 1;
    memcpy(ctx->slots[slot_index], row, row_bytes);
    ctx->slot_valid[slot_index] = 1;
    return 0;
}

static int fake_invalidate(void *context, uint64_t device_id,
                           size_t slot_index) {
    fake_backend_ctx *ctx = (fake_backend_ctx *)context;
    (void)device_id;
    if (ctx->invalidate_fail) return 1;
    if (slot_index >= FAKE_SLOTS) return 1;
    ctx->slot_valid[slot_index] = 0;
    return 0;
}

static int test_basic_lookup(void) {
    runtime_expert_seam seam = {0};
    runtime_expert_seam_config config = {
        .expert_capacity = 4,
        .lease_capacity = 4,
        .slot_count = FAKE_SLOTS,
        .row_bytes = FAKE_ROW_BYTES,
        .policy = HOT_ROW_CACHE_LRU
    };
    fake_backend_ctx ctx = {0};
    hot_row_cache_backend backend = {
        .context = &ctx,
        .upload_row = fake_upload,
        .invalidate_slot = fake_invalidate
    };

    if (runtime_expert_seam_init(&seam, &config, &backend, 0) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("init seam");

    expert_residency_descriptor desc = {
        .id = {1, 0, 0},
        .byte_size = 1024,
        .quant_type = 1,
        .eviction_priority = 0
    };
    if (runtime_expert_seam_register_expert(&seam, &desc) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("register expert");

    /* Move expert to READY state. */
    if (runtime_expert_seam_begin_load(&seam, desc.id,
                                        EXPERT_RESIDENCY_HOST_RAM, 0) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("begin load");
    if (runtime_expert_seam_finish_load(&seam, desc.id, 1) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("finish load");

    uint8_t row_data[FAKE_ROW_BYTES];
    memset(row_data, 0xAB, FAKE_ROW_BYTES);
    runtime_expert_seam_lease lease = {0};

    /* First lookup: cache miss, triggers upload. */
    if (runtime_expert_seam_lookup(&seam, desc.id, 42, 1, row_data, &lease) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("first lookup");
    if (lease.cache_hit != 0)
        return fail("first lookup should be miss");

    /* Release. */
    if (runtime_expert_seam_release(&seam, &lease) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("release first");

    /* Second lookup: cache hit. */
    if (runtime_expert_seam_lookup(&seam, desc.id, 42, 1, row_data, &lease) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("second lookup");
    if (lease.cache_hit != 1)
        return fail("second lookup should be hit");

    /* Release. */
    if (runtime_expert_seam_release(&seam, &lease) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("release second");

    /* Check stats. */
    runtime_expert_seam_stats stats;
    if (runtime_expert_seam_get_stats(&seam, &stats) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("get stats");
    if (stats.lookups != 2 || stats.hits != 1 || stats.misses != 1)
        return fail("stats mismatch");

    if (runtime_expert_seam_destroy(&seam) != RUNTIME_EXPERT_SEAM_OK)
        return fail("destroy seam");

    return 0;
}

static int test_cancellation(void) {
    runtime_expert_seam seam = {0};
    runtime_expert_seam_config config = {
        .expert_capacity = 4,
        .lease_capacity = 4,
        .slot_count = FAKE_SLOTS,
        .row_bytes = FAKE_ROW_BYTES,
        .policy = HOT_ROW_CACHE_LRU
    };
    fake_backend_ctx ctx = {0};
    hot_row_cache_backend backend = {
        .context = &ctx,
        .upload_row = fake_upload,
        .invalidate_slot = fake_invalidate
    };

    if (runtime_expert_seam_init(&seam, &config, &backend, 0) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("init seam");

    expert_residency_descriptor desc = {
        .id = {2, 0, 0},
        .byte_size = 1024,
        .quant_type = 1,
        .eviction_priority = 0
    };
    runtime_expert_seam_register_expert(&seam, &desc);
    runtime_expert_seam_begin_load(&seam, desc.id, EXPERT_RESIDENCY_HOST_RAM, 0);
    runtime_expert_seam_finish_load(&seam, desc.id, 1);

    uint8_t row_data[FAKE_ROW_BYTES];
    memset(row_data, 0xCD, FAKE_ROW_BYTES);
    runtime_expert_seam_lease lease = {0};

    if (runtime_expert_seam_lookup(&seam, desc.id, 99, 1, row_data, &lease) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("lookup for cancel");

    /* Cancel the lease. */
    if (runtime_expert_seam_cancel(&seam, lease.seam_lease_id) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("cancel");

    /* Release should still work (residency lease released, cache already done). */
    if (runtime_expert_seam_release(&seam, &lease) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("release after cancel");

    /* Cancel a nonexistent lease. */
    if (runtime_expert_seam_cancel(&seam, 9999) !=
        RUNTIME_EXPERT_SEAM_STATE)
        return fail("cancel nonexistent should fail");

    if (runtime_expert_seam_destroy(&seam) != RUNTIME_EXPERT_SEAM_OK)
        return fail("destroy");

    return 0;
}

static int test_fault_injection(void) {
    runtime_expert_seam seam = {0};
    runtime_expert_seam_config config = {
        .expert_capacity = 4,
        .lease_capacity = 4,
        .slot_count = FAKE_SLOTS,
        .row_bytes = FAKE_ROW_BYTES,
        .policy = HOT_ROW_CACHE_LRU
    };
    fake_backend_ctx ctx = {0};
    hot_row_cache_backend backend = {
        .context = &ctx,
        .upload_row = fake_upload,
        .invalidate_slot = fake_invalidate
    };

    if (runtime_expert_seam_init(&seam, &config, &backend, 0) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("init seam");

    expert_residency_descriptor desc = {
        .id = {3, 0, 0},
        .byte_size = 1024,
        .quant_type = 1,
        .eviction_priority = 0
    };
    runtime_expert_seam_register_expert(&seam, &desc);
    runtime_expert_seam_begin_load(&seam, desc.id, EXPERT_RESIDENCY_HOST_RAM, 0);
    runtime_expert_seam_finish_load(&seam, desc.id, 1);

    uint8_t row_data[FAKE_ROW_BYTES];
    memset(row_data, 0xEF, FAKE_ROW_BYTES);
    runtime_expert_seam_lease lease = {0};

    if (runtime_expert_seam_lookup(&seam, desc.id, 77, 1, row_data, &lease) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("lookup before fault");

    /* Inject fault: should roll back the in-flight lease. */
    size_t rolled_back = 0;
    if (runtime_expert_seam_inject_fault(&seam, &rolled_back) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("inject fault");
    if (rolled_back != 1)
        return fail("should roll back 1 lease");

    /* After fault, all lookups should fail. */
    if (runtime_expert_seam_lookup(&seam, desc.id, 88, 1, row_data, &lease) !=
        RUNTIME_EXPERT_SEAM_FAULT)
        return fail("lookup after fault should fail");

    /* Stats should reflect the fault. */
    runtime_expert_seam_stats stats;
    runtime_expert_seam_get_stats(&seam, &stats);
    if (stats.faults != 2) /* one from inject, one from lookup */
        return fail("fault stats mismatch");
    if (stats.rollbacks != 1)
        return fail("rollback stats mismatch");

    if (runtime_expert_seam_destroy(&seam) != RUNTIME_EXPERT_SEAM_OK)
        return fail("destroy");

    return 0;
}

static int test_backend_failure_rollback(void) {
    runtime_expert_seam seam = {0};
    runtime_expert_seam_config config = {
        .expert_capacity = 4,
        .lease_capacity = 4,
        .slot_count = FAKE_SLOTS,
        .row_bytes = FAKE_ROW_BYTES,
        .policy = HOT_ROW_CACHE_LRU
    };
    fake_backend_ctx ctx = {0};
    ctx.upload_fail = 1; /* Force upload failure. */
    hot_row_cache_backend backend = {
        .context = &ctx,
        .upload_row = fake_upload,
        .invalidate_slot = fake_invalidate
    };

    if (runtime_expert_seam_init(&seam, &config, &backend, 0) !=
        RUNTIME_EXPERT_SEAM_OK)
        return fail("init seam");

    expert_residency_descriptor desc = {
        .id = {4, 0, 0},
        .byte_size = 1024,
        .quant_type = 1,
        .eviction_priority = 0
    };
    runtime_expert_seam_register_expert(&seam, &desc);
    runtime_expert_seam_begin_load(&seam, desc.id, EXPERT_RESIDENCY_HOST_RAM, 0);
    runtime_expert_seam_finish_load(&seam, desc.id, 1);

    uint8_t row_data[FAKE_ROW_BYTES];
    memset(row_data, 0x12, FAKE_ROW_BYTES);
    runtime_expert_seam_lease lease = {0};

    /* Lookup should fail with BACKEND error (upload failed). */
    if (runtime_expert_seam_lookup(&seam, desc.id, 55, 1, row_data, &lease) !=
        RUNTIME_EXPERT_SEAM_BACKEND)
        return fail("lookup should fail on backend error");

    /* Residency lease should have been rolled back (no leak). */
    runtime_expert_seam_stats stats;
    runtime_expert_seam_get_stats(&seam, &stats);
    if (stats.active_leases != 0)
        return fail("residency lease should be rolled back");

    if (runtime_expert_seam_destroy(&seam) != RUNTIME_EXPERT_SEAM_OK)
        return fail("destroy");

    return 0;
}

static int test_destroy_refuses_inflight(void) {
    runtime_expert_seam seam = {0};
    runtime_expert_seam_config config = {
        .expert_capacity = 4,
        .lease_capacity = 4,
        .slot_count = FAKE_SLOTS,
        .row_bytes = FAKE_ROW_BYTES,
        .policy = HOT_ROW_CACHE_LRU
    };
    fake_backend_ctx ctx = {0};
    hot_row_cache_backend backend = {
        .context = &ctx,
        .upload_row = fake_upload,
        .invalidate_slot = fake_invalidate
    };

    runtime_expert_seam_init(&seam, &config, &backend, 0);

    expert_residency_descriptor desc = {
        .id = {5, 0, 0},
        .byte_size = 1024,
        .quant_type = 1,
        .eviction_priority = 0
    };
    runtime_expert_seam_register_expert(&seam, &desc);
    runtime_expert_seam_begin_load(&seam, desc.id, EXPERT_RESIDENCY_HOST_RAM, 0);
    runtime_expert_seam_finish_load(&seam, desc.id, 1);

    uint8_t row_data[FAKE_ROW_BYTES];
    runtime_expert_seam_lease lease = {0};
    runtime_expert_seam_lookup(&seam, desc.id, 11, 1, row_data, &lease);

    /* Destroy should refuse with BUSY. */
    if (runtime_expert_seam_destroy(&seam) != RUNTIME_EXPERT_SEAM_BUSY)
        return fail("destroy should refuse in-flight");

    /* Release and destroy should succeed. */
    runtime_expert_seam_release(&seam, &lease);
    if (runtime_expert_seam_destroy(&seam) != RUNTIME_EXPERT_SEAM_OK)
        return fail("destroy after release");

    return 0;
}

int main(void) {
    if (test_basic_lookup()) return 1;
    if (test_cancellation()) return 1;
    if (test_fault_injection()) return 1;
    if (test_backend_failure_rollback()) return 1;
    if (test_destroy_refuses_inflight()) return 1;
    printf("PASS: runtime expert seam tests\n");
    return 0;
}
