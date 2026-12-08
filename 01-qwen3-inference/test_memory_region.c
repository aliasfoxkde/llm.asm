#include "../shared/memory_region.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static int test_mapping_and_lifecycle(void) {
    memory_region region = {0};
    memory_region_mapping mappings[2];
    if (memory_region_init(&region, MEMORY_REGION_HOST_FILE,
                          MEMORY_REGION_IMMUTABLE, 7, 0, 0x1000, 4096, 64,
                          MEMORY_REGION_UNPINNED, 1, mappings, 2) != MEMORY_REGION_OK)
        return fail("initialize immutable file-backed region");
    if (memory_region_set_pin_state(&region, MEMORY_REGION_PINNED) !=
        MEMORY_REGION_OK)
        return fail("pin-state transition failed");
    if (memory_region_map(&region, 11, 0x2000, 4096) != MEMORY_REGION_OK ||
        memory_region_map(&region, 12, 0x3000, 8192) != MEMORY_REGION_OK ||
        region.mapping_count != 2 || mappings[0].device_id != 11 ||
        mappings[0].address != 0x2000 || mappings[0].size != 4096 ||
        mappings[1].device_id != 12 || mappings[1].address != 0x3000 ||
        mappings[1].size != 8192)
        return fail("attach separate mappings for two devices");
    if (memory_region_set_pin_state(&region, MEMORY_REGION_UNPINNED) !=
        MEMORY_REGION_BUSY)
        return fail("unpin accepted while device mappings are active");
    if (memory_region_map(&region, 11, 0x4000, 4096) != MEMORY_REGION_STATE)
        return fail("duplicate device mapping accepted");
    if (memory_region_map(&region, 13, 0x4000, 4096) != MEMORY_REGION_CAPACITY)
        return fail("mapping capacity was not enforced");
    if (memory_region_acquire(&region) != MEMORY_REGION_OK ||
        region.in_flight_references != 1)
        return fail("acquire in-flight reference");
    if (memory_region_map(&region, 13, 0x4000, 4096) != MEMORY_REGION_BUSY ||
        memory_region_unmap(&region, 11) != MEMORY_REGION_BUSY)
        return fail("mapping mutation while work is in flight");
    if (memory_region_begin_retire(&region) != MEMORY_REGION_OK ||
        memory_region_acquire(&region) != MEMORY_REGION_STATE)
        return fail("retiring region accepted a new reference");
    if (memory_region_finalize(&region) != MEMORY_REGION_BUSY ||
        memory_region_unmap(&region, 11) != MEMORY_REGION_BUSY)
        return fail("retired region released while referenced");
    if (memory_region_release(&region) != MEMORY_REGION_OK ||
        memory_region_unmap(&region, 11) != MEMORY_REGION_OK ||
        region.mapping_count != 1 || mappings[0].device_id != 12 ||
        mappings[0].address != 0x3000 ||
        memory_region_unmap(&region, 12) != MEMORY_REGION_OK ||
        memory_region_set_pin_state(&region, MEMORY_REGION_UNPINNED) !=
            MEMORY_REGION_OK ||
        memory_region_finalize(&region) != MEMORY_REGION_OK)
        return fail("drain mappings and finalize retired region");
    if (region.state != MEMORY_REGION_RELEASED || region.backing_address ||
        region.mapping_count || region.mappings)
        return fail("finalize retained backing or mapping metadata");
    if (memory_region_acquire(&region) != MEMORY_REGION_STATE)
        return fail("released region became usable");
    return 0;
}

static int test_validation_and_capacity(void) {
    memory_region region = {0};
    memory_region_mapping mappings[1];
    if (memory_region_init(&region, MEMORY_REGION_HOST_ANONYMOUS,
                           MEMORY_REGION_MUTABLE, 1, 0, 0x1000, 64, 64,
                           MEMORY_REGION_PINNED, 1, mappings, 1) != MEMORY_REGION_OK)
        return fail("initialize mutable host region");
    if (region.pin_state != MEMORY_REGION_PINNED ||
        region.mutability != MEMORY_REGION_MUTABLE)
        return fail("pin or mutability metadata was not preserved");
    if (memory_region_map(&region, 1, 0x2000, 63) != MEMORY_REGION_INVALID ||
        memory_region_map(&region, 1, 0x2001, 64) != MEMORY_REGION_INVALID ||
        memory_region_unmap(&region, 9) != MEMORY_REGION_STATE)
        return fail("invalid range, alignment, or unknown unmap accepted");
    if (memory_region_begin_retire(&region) != MEMORY_REGION_OK ||
        memory_region_set_pin_state(&region, MEMORY_REGION_UNPINNED) !=
            MEMORY_REGION_OK ||
        memory_region_finalize(&region) != MEMORY_REGION_OK)
        return fail("finalize region without mappings or references");
    return 0;
}

static int test_device_local_owner(void) {
    memory_region region = {0};
    if (memory_region_init(&region, MEMORY_REGION_DEVICE_LOCAL,
                           MEMORY_REGION_IMMUTABLE, 2, 17, 0x4000, 256, 256,
                           MEMORY_REGION_UNPINNED, 9, NULL, 0) != MEMORY_REGION_OK)
        return fail("initialize device-local region with an owner");
    if (region.device_owner_id != 17 ||
        memory_region_map(&region, 18, 0x8000, 256) != MEMORY_REGION_STATE)
        return fail("device-local owner or peer-map boundary violated");
    if (memory_region_begin_retire(&region) != MEMORY_REGION_OK ||
        memory_region_finalize(&region) != MEMORY_REGION_OK)
        return fail("finalize device-local region");
    return 0;
}

static int test_duplicate_init_and_reference_overflow(void) {
    memory_region region = {0};
    memory_region_mapping mappings[1];
    if (memory_region_init(&region, MEMORY_REGION_HOST_ANONYMOUS,
                          MEMORY_REGION_IMMUTABLE, 3, 0, 0x1000, 64, 64,
                          MEMORY_REGION_UNPINNED, 1, mappings, 1) != MEMORY_REGION_OK)
        return fail("initialize descriptor for overflow checks");
    if (memory_region_init(&region, MEMORY_REGION_HOST_FILE,
                           MEMORY_REGION_MUTABLE, 4, 0, 0x2000, 128, 64,
                           MEMORY_REGION_UNPINNED, 2, mappings, 1) !=
            MEMORY_REGION_INVALID ||
        region.backing_address != 0x1000 || region.size != 64)
        return fail("duplicate initialization was accepted or damaged descriptor");
    region.in_flight_references = SIZE_MAX;
    if (memory_region_acquire(&region) != MEMORY_REGION_OVERFLOW ||
        region.in_flight_references != SIZE_MAX)
        return fail("in-flight reference overflow was not rejected safely");
    region.in_flight_references = 0;
    if (memory_region_begin_retire(&region) != MEMORY_REGION_OK ||
        memory_region_finalize(&region) != MEMORY_REGION_OK)
        return fail("finalize overflow-check descriptor");
    return 0;
}

static int test_invalid_descriptors(void) {
    memory_region region = {0};
    memory_region_mapping mappings[1];
    if (memory_region_init(NULL, MEMORY_REGION_HOST_FILE,
                           MEMORY_REGION_IMMUTABLE, 1, 0, 0x1000, 64, 64,
                           MEMORY_REGION_UNPINNED, 1, mappings, 1) != MEMORY_REGION_INVALID)
        return fail("null descriptor accepted");
    if (memory_region_init(&region, MEMORY_REGION_HOST_FILE,
                           MEMORY_REGION_IMMUTABLE, 1, 0, 0x1001, 64, 64,
                           MEMORY_REGION_UNPINNED, 1, mappings, 1) != MEMORY_REGION_INVALID)
        return fail("misaligned backing address accepted");
    if (memory_region_init(&region, MEMORY_REGION_HOST_FILE,
                           MEMORY_REGION_IMMUTABLE, 1, 0, 0x1000, 64, 3,
                           MEMORY_REGION_UNPINNED, 1, mappings, 1) != MEMORY_REGION_INVALID)
        return fail("non-power-of-two alignment accepted");
    if (memory_region_init(&region, MEMORY_REGION_DEVICE_LOCAL,
                           MEMORY_REGION_IMMUTABLE, 1, 0, 0x1000, 64, 64,
                           MEMORY_REGION_UNPINNED, 1, NULL, 0) != MEMORY_REGION_INVALID)
        return fail("device-local memory without a device owner accepted");
    if (memory_region_init(&region, MEMORY_REGION_HOST_FILE,
                           MEMORY_REGION_IMMUTABLE, 1, 2, 0x1000, 64, 64,
                           MEMORY_REGION_PINNED, 1, NULL, 0) != MEMORY_REGION_INVALID)
        return fail("host backing with device owner accepted");
    if (memory_region_init(&region, MEMORY_REGION_HOST_FILE,
                           MEMORY_REGION_IMMUTABLE, 1, 0, 0x1000, 64, 64,
                           MEMORY_REGION_UNPINNED, 1, NULL, 1) != MEMORY_REGION_INVALID)
        return fail("nonzero mapping capacity without storage accepted");
    return 0;
}

int main(void) {
    if (test_mapping_and_lifecycle() || test_validation_and_capacity() ||
        test_device_local_owner() || test_duplicate_init_and_reference_overflow() ||
        test_invalid_descriptors())
        return 1;
    puts("Memory-region lifecycle contract: PASS");
    return 0;
}
