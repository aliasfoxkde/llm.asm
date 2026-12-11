#define _POSIX_C_SOURCE 200809L

#include "inkling_bf16_mapping.h"

#include <limits.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int mapping_is_empty(const inkling_bf16_mapping *mapping) {
    const inkling_bf16_tensor_range *view = &mapping->view;
    return !mapping->mapping_base && !mapping->mapping_size &&
           !view->ggml_type_id && !view->rank && !view->dimensions[0] &&
           !view->dimensions[1] && !view->tensor_byte_size && !view->first_row &&
           !view->row_count && !view->payload_byte_size && !view->row_payload;
}

int inkling_bf16_map_rows(int fd, const inkling_open_file_identity *expected_identity,
                          const inkling_bf16_catalog_tensor *tensor,
                          uint64_t first_row, uint64_t row_count,
                          inkling_bf16_mapping *mapping) {
    if (fd < 0 || !expected_identity || !tensor || !mapping ||
        !mapping_is_empty(mapping) || tensor->ggml_type_id != INKLING_GGML_TYPE_BF16 ||
        tensor->rank != 2 || !tensor->dimensions[0] || !tensor->dimensions[1] ||
        tensor->tensor_offset % _Alignof(uint16_t) != 0 ||
        tensor->dimensions[0] > UINT64_MAX / sizeof(uint16_t) || !row_count ||
        first_row >= tensor->dimensions[1] ||
        row_count > tensor->dimensions[1] - first_row)
        return 1;

    const uint64_t row_bytes = tensor->dimensions[0] * sizeof(uint16_t);
    if (tensor->dimensions[1] > UINT64_MAX / row_bytes ||
        tensor->tensor_byte_size != tensor->dimensions[1] * row_bytes ||
        row_count > UINT64_MAX / row_bytes)
        return 1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_dev != expected_identity->device ||
        (uint64_t)st.st_ino != expected_identity->inode ||
        (uint64_t)st.st_size != expected_identity->file_size)
        return 2;

    const uint64_t file_size = (uint64_t)st.st_size;
    if (tensor->tensor_offset > file_size ||
        tensor->tensor_byte_size > file_size - tensor->tensor_offset ||
        first_row > UINT64_MAX / row_bytes)
        return 1;

    const uint64_t row_offset = first_row * row_bytes;
    if (tensor->tensor_offset > UINT64_MAX - row_offset)
        return 1;
    const uint64_t absolute_offset = tensor->tensor_offset + row_offset;
    const uint64_t payload_bytes = row_count * row_bytes;
    if (absolute_offset > file_size || payload_bytes > file_size - absolute_offset ||
        absolute_offset > (uint64_t)INT64_MAX)
        return 1;

    const long page_size_long = sysconf(_SC_PAGESIZE);
    if (page_size_long <= 0)
        return 3;
    const uint64_t page_size = (uint64_t)page_size_long;
    const uint64_t aligned_offset = absolute_offset - absolute_offset % page_size;
    const uint64_t delta = absolute_offset - aligned_offset;
    if (delta > SIZE_MAX || payload_bytes > SIZE_MAX - (size_t)delta ||
        aligned_offset > (uint64_t)INT64_MAX)
        return 1;

    const size_t map_size = (size_t)delta + (size_t)payload_bytes;
    void *base = mmap(NULL, map_size, PROT_READ, MAP_PRIVATE, fd, (off_t)aligned_offset);
    if (base == MAP_FAILED)
        return 3;

    inkling_bf16_mapping candidate = {0};
    candidate.mapping_base = base;
    candidate.mapping_size = map_size;
    candidate.view.ggml_type_id = tensor->ggml_type_id;
    candidate.view.rank = tensor->rank;
    candidate.view.dimensions[0] = tensor->dimensions[0];
    candidate.view.dimensions[1] = tensor->dimensions[1];
    candidate.view.tensor_byte_size = tensor->tensor_byte_size;
    candidate.view.first_row = first_row;
    candidate.view.row_count = row_count;
    candidate.view.payload_byte_size = payload_bytes;
    candidate.view.row_payload = (const uint16_t *)((const uint8_t *)base + (size_t)delta);
    *mapping = candidate;
    return 0;
}

int inkling_bf16_unmap(inkling_bf16_mapping *mapping) {
    if (!mapping || !mapping->mapping_base || !mapping->mapping_size)
        return 1;
    if (munmap(mapping->mapping_base, mapping->mapping_size) != 0)
        return 2;
    *mapping = (inkling_bf16_mapping){0};
    return 0;
}
