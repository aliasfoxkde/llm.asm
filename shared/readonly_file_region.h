#ifndef LLMA_READONLY_FILE_REGION_H
#define LLMA_READONLY_FILE_REGION_H

#include "memory_region.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    READONLY_FILE_REGION_OK = 0,
    READONLY_FILE_REGION_INVALID = 1,
    READONLY_FILE_REGION_STATE = 2,
    READONLY_FILE_REGION_BUSY = 3,
    READONLY_FILE_REGION_IO = 4,
    READONLY_FILE_REGION_OVERFLOW = 5
} readonly_file_region_result;

#define READONLY_FILE_REGION_MAX_DEVICE_MAPPINGS 8

/*
 * Read-only, whole-file mapping. Initialize this descriptor to zero, keep it at
 * a stable address while open, serialize operations externally, and prevent
 * writers from changing/truncating the file while the view is live.
 */
typedef struct {
    const uint8_t *data;
    size_t size;
    uint64_t filesystem_device;
    uint64_t file_inode;
    memory_region_mapping device_mappings[
        READONLY_FILE_REGION_MAX_DEVICE_MAPPINGS];
    memory_region region;
} readonly_file_region;

/* Open a non-empty regular file without copying it into a heap allocation. */
readonly_file_region_result readonly_file_region_open(
    readonly_file_region *file_region, const char *path, uint64_t owner_id,
    uint64_t generation);

/* Retire and unmap. Returns BUSY while references or device mappings remain. */
readonly_file_region_result readonly_file_region_close(
    readonly_file_region *file_region);

#ifdef __cplusplus
}
#endif

#endif
