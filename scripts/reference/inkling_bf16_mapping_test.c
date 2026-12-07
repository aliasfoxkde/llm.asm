#define _POSIX_C_SOURCE 200809L

#include "inkling_bf16_mapping.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { FIXTURE_BYTES = 256, TENSOR_OFFSET = 128, INPUT_WIDTH = 4, OUTPUT_ROWS = 3 };

static void assert_empty(const inkling_bf16_mapping *mapping) {
    assert(mapping->mapping_base == NULL);
    assert(mapping->mapping_size == 0);
    assert(mapping->view.row_payload == NULL);
    assert(mapping->view.row_count == 0);
}

int main(void) {
    char path[] = "/tmp/inkling-bf16-map-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    assert(unlink(path) == 0);
    assert(ftruncate(fd, FIXTURE_BYTES) == 0);

    uint16_t tensor_values[INPUT_WIDTH * OUTPUT_ROWS];
    for (size_t i = 0; i < sizeof(tensor_values) / sizeof(tensor_values[0]); ++i)
        tensor_values[i] = (uint16_t)(0x3f00U + i);
    assert(pwrite(fd, tensor_values, sizeof(tensor_values), TENSOR_OFFSET) ==
           (ssize_t)sizeof(tensor_values));

    struct stat st;
    assert(fstat(fd, &st) == 0);
    const inkling_open_file_identity identity = {
        .device = (uint64_t)st.st_dev,
        .inode = (uint64_t)st.st_ino,
        .file_size = (uint64_t)st.st_size,
    };
    const inkling_bf16_catalog_tensor tensor = {
        .ggml_type_id = INKLING_GGML_TYPE_BF16,
        .rank = 2,
        .dimensions = {INPUT_WIDTH, OUTPUT_ROWS},
        .tensor_offset = TENSOR_OFFSET,
        .tensor_byte_size = sizeof(tensor_values),
    };

    inkling_bf16_mapping mapping = {0};
    assert(inkling_bf16_map_rows(fd, &identity, &tensor, 1, 2, &mapping) == 0);
    assert(mapping.view.first_row == 1);
    assert(mapping.view.row_count == 2);
    assert(mapping.view.payload_byte_size == 2 * INPUT_WIDTH * sizeof(uint16_t));
    for (size_t i = 0; i < 2 * INPUT_WIDTH; ++i)
        assert(mapping.view.row_payload[i] == tensor_values[INPUT_WIDTH + i]);
    assert(inkling_bf16_map_rows(fd, &identity, &tensor, 0, 1, &mapping) == 1);
    assert(mapping.view.row_payload[0] == tensor_values[INPUT_WIDTH]);
    assert(inkling_bf16_unmap(&mapping) == 0);
    assert_empty(&mapping);

    inkling_open_file_identity wrong_identity = identity;
    wrong_identity.inode++;
    assert(inkling_bf16_map_rows(fd, &wrong_identity, &tensor, 1, 2, &mapping) == 2);
    assert_empty(&mapping);
    wrong_identity = identity;
    wrong_identity.file_size++;
    assert(inkling_bf16_map_rows(fd, &wrong_identity, &tensor, 1, 2, &mapping) == 2);
    assert_empty(&mapping);
    assert(inkling_bf16_map_rows(-1, &identity, &tensor, 1, 2, &mapping) == 1);
    assert_empty(&mapping);

    inkling_bf16_catalog_tensor invalid = tensor;
    invalid.ggml_type_id = 0;
    assert(inkling_bf16_map_rows(fd, &identity, &invalid, 1, 2, &mapping) == 1);
    invalid = tensor;
    invalid.rank = 1;
    assert(inkling_bf16_map_rows(fd, &identity, &invalid, 1, 2, &mapping) == 1);
    invalid = tensor;
    invalid.dimensions[0]++;
    assert(inkling_bf16_map_rows(fd, &identity, &invalid, 1, 2, &mapping) == 1);
    invalid = tensor;
    invalid.tensor_byte_size--;
    assert(inkling_bf16_map_rows(fd, &identity, &invalid, 1, 2, &mapping) == 1);
    invalid = tensor;
    invalid.tensor_offset++;
    assert(inkling_bf16_map_rows(fd, &identity, &invalid, 0, 1, &mapping) == 1);
    assert(inkling_bf16_map_rows(fd, &identity, &tensor, OUTPUT_ROWS, 1, &mapping) == 1);
    assert(inkling_bf16_map_rows(fd, &identity, &tensor, 0, 0, &mapping) == 1);
    invalid = tensor;
    invalid.tensor_offset = UINT64_MAX;
    assert(inkling_bf16_map_rows(fd, &identity, &invalid, 0, 1, &mapping) == 1);
    invalid = tensor;
    invalid.tensor_offset = FIXTURE_BYTES - 4;
    assert(inkling_bf16_map_rows(fd, &identity, &invalid, 0, 1, &mapping) == 1);
    assert_empty(&mapping);
    assert(inkling_bf16_unmap(&mapping) == 1);
    assert(close(fd) == 0);

    puts("PASS P1.361 BF16 read-only mapping and rejection cases");
    return 0;
}
