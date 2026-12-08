#define _POSIX_C_SOURCE 200809L

#include "readonly_file_region.h"

#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

readonly_file_region_result readonly_file_region_open(
    readonly_file_region *file_region, const char *path, uint64_t owner_id,
    uint64_t generation) {
    int descriptor;
    int close_result;
    struct stat metadata;
    long page_size;
    void *mapping;
    size_t file_size;
    memory_region descriptor_state = {0};

    if (!file_region || !path || !owner_id || !generation)
        return READONLY_FILE_REGION_INVALID;
    if (file_region->region.state != MEMORY_REGION_UNINITIALIZED)
        return READONLY_FILE_REGION_STATE;
    memset(file_region, 0, sizeof(*file_region));

    descriptor = open(path, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) return READONLY_FILE_REGION_IO;
    if (fstat(descriptor, &metadata) != 0) {
        (void)close(descriptor);
        return READONLY_FILE_REGION_IO;
    }
    if (!S_ISREG(metadata.st_mode) || metadata.st_size <= 0) {
        (void)close(descriptor);
        return READONLY_FILE_REGION_INVALID;
    }
    if ((uintmax_t)metadata.st_size > (uintmax_t)SIZE_MAX) {
        (void)close(descriptor);
        return READONLY_FILE_REGION_OVERFLOW;
    }

    page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || (page_size & (page_size - 1)) != 0) {
        (void)close(descriptor);
        return READONLY_FILE_REGION_IO;
    }
    file_size = (size_t)metadata.st_size;
    mapping = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, descriptor, 0);
    if (mapping == MAP_FAILED) {
        (void)close(descriptor);
        return READONLY_FILE_REGION_IO;
    }
    close_result = close(descriptor);
    if (close_result != 0) {
        (void)munmap(mapping, file_size);
        return READONLY_FILE_REGION_IO;
    }

    if (memory_region_init(
            &descriptor_state, MEMORY_REGION_HOST_FILE,
            MEMORY_REGION_IMMUTABLE, owner_id, 0, (uintptr_t)mapping,
            file_size, (size_t)page_size, MEMORY_REGION_UNPINNED, generation,
            file_region->device_mappings,
            READONLY_FILE_REGION_MAX_DEVICE_MAPPINGS) != MEMORY_REGION_OK) {
        (void)munmap(mapping, file_size);
        return READONLY_FILE_REGION_INVALID;
    }

    file_region->data = (const uint8_t *)mapping;
    file_region->size = file_size;
    file_region->filesystem_device = (uint64_t)metadata.st_dev;
    file_region->file_inode = (uint64_t)metadata.st_ino;
    file_region->region = descriptor_state;
    return READONLY_FILE_REGION_OK;
}

readonly_file_region_result readonly_file_region_close(
    readonly_file_region *file_region) {
    memory_region_result region_result;

    if (!file_region) return READONLY_FILE_REGION_INVALID;
    if (file_region->region.state == MEMORY_REGION_LIVE) {
        if (file_region->region.in_flight_references ||
            file_region->region.mapping_count)
            return READONLY_FILE_REGION_BUSY;
        region_result = memory_region_begin_retire(&file_region->region);
        if (region_result != MEMORY_REGION_OK)
            return READONLY_FILE_REGION_STATE;
    } else if (file_region->region.state != MEMORY_REGION_RETIRING) {
        return READONLY_FILE_REGION_STATE;
    }

    if (file_region->data && file_region->size) {
        if (munmap((void *)file_region->data, file_region->size) != 0)
            return READONLY_FILE_REGION_IO;
        file_region->data = NULL;
        file_region->size = 0;
    }
    region_result = memory_region_finalize(&file_region->region);
    if (region_result != MEMORY_REGION_OK)
        return region_result == MEMORY_REGION_BUSY ? READONLY_FILE_REGION_BUSY
                                                  : READONLY_FILE_REGION_STATE;
    memset(file_region, 0, sizeof(*file_region));
    return READONLY_FILE_REGION_OK;
}
