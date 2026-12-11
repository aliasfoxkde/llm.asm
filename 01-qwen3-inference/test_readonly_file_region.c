#define _POSIX_C_SOURCE 200809L

#include "../shared/readonly_file_region.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static int write_all(int descriptor, const uint8_t *bytes, size_t size) {
    size_t offset = 0;
    while (offset < size) {
        ssize_t written = write(descriptor, bytes + offset, size - offset);
        if (written <= 0) return -1;
        offset += (size_t)written;
    }
    return 0;
}

static int test_open_close_reopen_identity(void) {
    char path[] = "/tmp/llm-asm-file-region-XXXXXX";
    uint8_t expected[8203];
    readonly_file_region region = {0};
    readonly_file_region reopened = {0};
    int descriptor = mkstemp(path);
    size_t index;
    uint64_t filesystem_device;
    uint64_t file_inode;

    if (descriptor < 0) return fail("create temporary mapping file");
    for (index = 0; index < sizeof(expected); ++index)
        expected[index] = (uint8_t)((index * 37u + (index >> 5)) & 0xffu);
    if (write_all(descriptor, expected, sizeof(expected)) != 0 ||
        fsync(descriptor) != 0 || close(descriptor) != 0)
        return fail("write deterministic file contents");

    if (readonly_file_region_open(&region, path, 7, 1) !=
        READONLY_FILE_REGION_OK)
        return fail("open read-only mapping");
    if (region.size != sizeof(expected) || !region.data ||
        region.region.backing != MEMORY_REGION_HOST_FILE ||
        region.region.mutability != MEMORY_REGION_IMMUTABLE ||
        region.region.state != MEMORY_REGION_LIVE ||
        region.region.owner_id != 7 || region.region.generation != 1 ||
        memcmp(region.data, expected, sizeof(expected)) != 0)
        return fail("mapped bytes or immutable region metadata mismatch");
    if (!region.file_inode)
        return fail("file identity metadata missing");
    filesystem_device = region.filesystem_device;
    file_inode = region.file_inode;
    if (readonly_file_region_open(&region, path, 8, 2) !=
        READONLY_FILE_REGION_STATE)
        return fail("double-open accepted");
    if (memory_region_acquire(&region.region) != MEMORY_REGION_OK ||
        readonly_file_region_close(&region) != READONLY_FILE_REGION_BUSY ||
        region.region.state != MEMORY_REGION_LIVE ||
        memory_region_release(&region.region) != MEMORY_REGION_OK)
        return fail("close did not refuse an in-flight reference safely");
    if (memory_region_map(&region.region, 3, (uintptr_t)region.data,
                          region.size) != MEMORY_REGION_OK ||
        readonly_file_region_close(&region) != READONLY_FILE_REGION_BUSY ||
        memory_region_unmap(&region.region, 3) != MEMORY_REGION_OK)
        return fail("close did not retain device mapping lifecycle metadata");
    if (readonly_file_region_close(&region) != READONLY_FILE_REGION_OK ||
        region.data || region.size ||
        region.region.state != MEMORY_REGION_UNINITIALIZED)
        return fail("close did not release mapping and descriptor state");

    if (readonly_file_region_open(&reopened, path, 7, 2) !=
        READONLY_FILE_REGION_OK)
        return fail("reopen mapping");
    if (reopened.filesystem_device != filesystem_device ||
        reopened.file_inode != file_inode ||
        reopened.size != sizeof(expected) ||
        memcmp(reopened.data, expected, sizeof(expected)) != 0)
        return fail("reopened file identity or contents changed");
    if (readonly_file_region_close(&reopened) != READONLY_FILE_REGION_OK)
        return fail("close reopened mapping");
    if (unlink(path) != 0) return fail("remove temporary file");
    return 0;
}

static int test_rejected_sources(void) {
    char empty_path[] = "/tmp/llm-asm-empty-region-XXXXXX";
    readonly_file_region region = {0};
    int descriptor = mkstemp(empty_path);

    if (descriptor < 0) return fail("create empty temporary file");
    if (close(descriptor) != 0) return fail("close empty temporary file");
    if (readonly_file_region_open(&region, "/path/that/does/not/exist", 1,
                                  1) != READONLY_FILE_REGION_IO)
        return fail("missing source did not return I/O error");
    if (readonly_file_region_open(&region, empty_path, 1, 1) !=
        READONLY_FILE_REGION_INVALID)
        return fail("empty file accepted as a mapped region");
    if (readonly_file_region_open(&region, empty_path, 0, 1) !=
        READONLY_FILE_REGION_INVALID)
        return fail("zero owner accepted");
    if (unlink(empty_path) != 0) return fail("remove empty temporary file");
    if (readonly_file_region_close(&region) != READONLY_FILE_REGION_STATE)
        return fail("close accepted an unopened region");
    return 0;
}

static int test_sparse_large_mapping(void) {
    char path[] = "/tmp/llm-asm-large-region-XXXXXX";
    static const off_t length = (off_t)64 * 1024 * 1024;
    const uint8_t first = 0x39;
    const uint8_t last = 0xc7;
    readonly_file_region region = {0};
    int descriptor = mkstemp(path);

    if (descriptor < 0) return fail("create sparse mapping file");
    if (ftruncate(descriptor, length) != 0 ||
        pwrite(descriptor, &first, sizeof(first), 0) != (ssize_t)sizeof(first) ||
        pwrite(descriptor, &last, sizeof(last), length - 1) != (ssize_t)sizeof(last) ||
        close(descriptor) != 0)
        return fail("prepare sparse mapping file");
    if (readonly_file_region_open(&region, path, 9, 3) !=
        READONLY_FILE_REGION_OK)
        return fail("map sparse file larger than resident test data");
    if (region.size != (size_t)length || region.data[0] != first ||
        region.data[region.size - 1] != last)
        return fail("large mapping length or boundary data mismatch");
    if (readonly_file_region_close(&region) != READONLY_FILE_REGION_OK)
        return fail("close sparse large mapping");
    if (unlink(path) != 0) return fail("remove sparse mapping file");
    return 0;
}

int main(void) {
    if (test_open_close_reopen_identity() || test_rejected_sources() ||
        test_sparse_large_mapping())
        return 1;
    puts("Read-only file region: PASS");
    return 0;
}
