#include "inkling_q4_k_runtime.h"
#include "inkling_q5_k_runtime.h"
#include "inkling_q6_k_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int quantize_q8_k_scalar_safe(const float *, uint64_t, void *);

static int read_exact(void * data, size_t size) {
    uint8_t * cursor = data;
    while (size != 0) {
        const size_t count = fread(cursor, 1, size, stdin);
        if (count == 0) return 0;
        cursor += count;
        size -= count;
    }
    return 1;
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    const uint32_t type = (uint32_t)strtoul(argv[1], NULL, 10);
    uint32_t rows = 0;
    uint32_t width = 0;
    uint64_t weight_bytes = 0;
    if (!read_exact(&rows, sizeof(rows)) || !read_exact(&width, sizeof(width)) ||
        !read_exact(&weight_bytes, sizeof(weight_bytes)) || rows == 0 || rows > 4096 ||
        width == 0 || width > 16384 || width % 256 != 0 || weight_bytes == 0 ||
        weight_bytes > UINT64_C(64) * 1024 * 1024) return 2;
    const uint64_t blocks = width / 256;
    const uint64_t block_bytes = type == INKLING_GGML_TYPE_Q4_K ? INKLING_Q4_K_BLOCK_BYTES :
                                 type == INKLING_GGML_TYPE_Q5_K ? INKLING_Q5_K_BLOCK_BYTES :
                                 type == INKLING_GGML_TYPE_Q6_K ? INKLING_Q6_K_BLOCK_BYTES : 0;
    if (block_bytes == 0 || rows > UINT64_MAX / (blocks * block_bytes) ||
        weight_bytes != rows * blocks * block_bytes) return 2;
    const uint64_t q8_bytes = blocks * 292;
    uint8_t * weights = malloc((size_t)weight_bytes);
    uint8_t * q8 = malloc((size_t)q8_bytes);
    float * activation = malloc((size_t)width * sizeof(*activation));
    float * output = calloc(rows, sizeof(*output));
    if (!weights || !q8 || !activation || !output ||
        !read_exact(weights, (size_t)weight_bytes) ||
        !read_exact(activation, (size_t)width * sizeof(*activation))) return 3;
    int status = quantize_q8_k_scalar_safe(activation, blocks, q8);
    if (status == 0 && type == INKLING_GGML_TYPE_Q4_K) {
        const inkling_q4_k_tensor_range view = {type, 2, {width, rows}, weight_bytes,
                                                0, rows, weight_bytes, weights};
        status = inkling_q4_k_project_range(&view, q8, blocks, output);
    } else if (status == 0 && type == INKLING_GGML_TYPE_Q5_K) {
        const inkling_q5_k_tensor_range view = {type, 2, {width, rows}, weight_bytes,
                                                0, rows, weight_bytes, weights};
        status = inkling_q5_k_project_range(&view, q8, blocks, output);
    } else if (status == 0 && type == INKLING_GGML_TYPE_Q6_K) {
        const inkling_q6_k_tensor_range view = {type, 2, {width, rows}, weight_bytes,
                                                0, rows, weight_bytes, weights};
        status = inkling_q6_k_project_range(&view, q8, blocks, output);
    }
    if (status == 0 &&
        (fwrite(output, sizeof(*output), rows, stdout) != rows ||
         fwrite(q8, 1, (size_t)q8_bytes, stdout) != q8_bytes)) status = 4;
    free(output);
    free(activation);
    free(q8);
    free(weights);
    return status;
}
