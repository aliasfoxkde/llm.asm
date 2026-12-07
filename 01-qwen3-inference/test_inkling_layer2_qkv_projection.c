#include "../shared/inkling_q5_k_runtime.h"
#include "../shared/inkling_q6_k_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int quantize_q8_k_scalar_safe(const float *, uint64_t, void *);
extern void matmul_set_fp16_safe(uint64_t);
extern void matmul_q8_0_range_scalar_safe(const void *, const float *, float *,
                                          uint64_t, uint64_t, uint64_t);

enum { WIDTH = 2304, Q8_K_BYTES = 292, Q8_0_BYTES = 34 };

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
    const uint32_t mode = (uint32_t)strtoul(argv[1], NULL, 10);
    uint32_t rows = 0;
    uint64_t weight_bytes = 0;
    if (!read_exact(&rows, sizeof(rows)) || !read_exact(&weight_bytes, sizeof(weight_bytes)) ||
        rows == 0 || rows > 4096 || weight_bytes == 0 ||
        weight_bytes > UINT64_C(16) * 1024 * 1024)
        return 2;

    uint8_t * weights = malloc((size_t)weight_bytes);
    float * activation = malloc(WIDTH * sizeof(*activation));
    float * output = calloc(rows, sizeof(*output));
    if (!weights || !activation || !output || !read_exact(weights, (size_t)weight_bytes) ||
        !read_exact(activation, WIDTH * sizeof(*activation))) return 3;

    int status = 0;
    if (mode == 6 || mode == 5) {
        enum { QK_BLOCKS = WIDTH / 256 };
        uint8_t q8[QK_BLOCKS * Q8_K_BYTES];
        if (quantize_q8_k_scalar_safe(activation, QK_BLOCKS, q8) != 0) return 4;
        if (mode == 6) {
            inkling_q6_k_tensor_range view = {
                INKLING_GGML_TYPE_Q6_K, 2, {WIDTH, rows}, weight_bytes,
                0, rows, weight_bytes, weights,
            };
            status = inkling_q6_k_project_range(&view, q8, QK_BLOCKS, output);
        } else {
            inkling_q5_k_tensor_range view = {
                INKLING_GGML_TYPE_Q5_K, 2, {WIDTH, rows}, weight_bytes,
                0, rows, weight_bytes, weights,
            };
            status = inkling_q5_k_project_range(&view, q8, QK_BLOCKS, output);
        }
        if (status == 0 &&
            (fwrite(output, sizeof(*output), rows, stdout) != rows ||
             fwrite(q8, 1, sizeof(q8), stdout) != sizeof(q8))) status = 5;
    } else if (mode == 8) {
        const uint64_t blocks = WIDTH / 32;
        const uint64_t expected = (uint64_t)rows * blocks * Q8_0_BYTES;
        if (weight_bytes != expected) return 6;
        uint8_t * split = malloc((size_t)weight_bytes);
        if (!split) return 3;
        const uint64_t row_bytes = blocks * Q8_0_BYTES;
        for (uint32_t row = 0; row < rows; ++row) {
            const uint8_t * source = weights + row * row_bytes;
            uint8_t * destination = split + row * row_bytes;
            for (uint64_t block = 0; block < blocks; ++block) {
                const uint8_t * input = source + block * Q8_0_BYTES;
                for (uint32_t lane = 0; lane < 32; ++lane)
                    destination[block * 32 + lane] = input[2 + lane];
                destination[WIDTH + block * 2] = input[0];
                destination[WIDTH + block * 2 + 1] = input[1];
            }
        }
        matmul_set_fp16_safe(1);
        matmul_q8_0_range_scalar_safe(split, activation, output, WIDTH, 0, rows);
        if (fwrite(output, sizeof(*output), rows, stdout) != rows) status = 5;
        free(split);
    } else {
        status = 7;
    }

    free(output);
    free(activation);
    free(weights);
    return status;
}
