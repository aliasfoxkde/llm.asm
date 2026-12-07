#include "inkling_q5_k_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int quantize_q8_k_scalar_safe(const float *, uint64_t, void *);

static int read_exact(void *data, size_t size) {
    uint8_t *cursor = data;
    while (size != 0) {
        const size_t count = fread(cursor, 1, size, stdin);
        if (count == 0) return 0;
        cursor += count;
        size -= count;
    }
    return 1;
}

int main(void) {
    uint32_t rows = 0;
    uint32_t width = 0;
    uint64_t weight_bytes = 0;
    if (!read_exact(&rows, sizeof(rows)) || !read_exact(&width, sizeof(width)) ||
        !read_exact(&weight_bytes, sizeof(weight_bytes)) || rows == 0 || rows > 4096 ||
        width == 0 || width > 16384 || width % 256 != 0 || weight_bytes == 0 ||
        weight_bytes > UINT64_C(64) * 1024 * 1024) return 2;

    const uint64_t blocks_per_row = width / 256;
    const uint64_t expected_weight_bytes = (uint64_t)rows * blocks_per_row * 176;
    if (weight_bytes != expected_weight_bytes) return 2;
    const uint64_t q8_bytes = blocks_per_row * 292;
    uint8_t *weights = malloc((size_t)weight_bytes);
    uint8_t *activation_q8 = malloc((size_t)q8_bytes);
    float *activation = malloc((size_t)width * sizeof(*activation));
    float *output = calloc(rows, sizeof(*output));
    if (!weights || !activation_q8 || !activation || !output ||
        !read_exact(weights, (size_t)weight_bytes) ||
        !read_exact(activation, (size_t)width * sizeof(*activation))) return 3;

    int status = quantize_q8_k_scalar_safe(activation, blocks_per_row, activation_q8);
    const inkling_q5_k_tensor_range tensor = {
        INKLING_GGML_TYPE_Q5_K, 2, {width, rows}, weight_bytes,
        0, rows, weight_bytes, weights,
    };
    if (status == 0)
        status = inkling_q5_k_project_range(&tensor, activation_q8,
                                            blocks_per_row, output);
    if (status == 0 &&
        (fwrite(output, sizeof(*output), rows, stdout) != rows ||
         fwrite(activation_q8, 1, (size_t)q8_bytes, stdout) != q8_bytes))
        status = 4;

    free(output);
    free(activation);
    free(activation_q8);
    free(weights);
    return status;
}
