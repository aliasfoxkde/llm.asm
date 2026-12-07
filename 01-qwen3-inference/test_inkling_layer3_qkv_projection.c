#include "../shared/inkling_q4_k_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int quantize_q8_k_scalar_safe(const float *, uint64_t, void *);

enum { WIDTH = 2304, Q8_K_BYTES = 292, QK_BLOCKS = WIDTH / 256 };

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
    if (argc != 2 || strtoul(argv[1], NULL, 10) != 12) return 2;

    uint32_t rows = 0;
    uint64_t weight_bytes = 0;
    if (!read_exact(&rows, sizeof(rows)) || !read_exact(&weight_bytes, sizeof(weight_bytes)) ||
        rows == 0 || rows > 4096 || weight_bytes == 0 ||
        weight_bytes > UINT64_C(16) * 1024 * 1024) return 2;

    uint8_t * weights = malloc((size_t)weight_bytes);
    float * activation = malloc(WIDTH * sizeof(*activation));
    float * output = calloc(rows, sizeof(*output));
    uint8_t q8[QK_BLOCKS * Q8_K_BYTES];
    if (!weights || !activation || !output ||
        !read_exact(weights, (size_t)weight_bytes) ||
        !read_exact(activation, WIDTH * sizeof(*activation))) return 3;

    int status = quantize_q8_k_scalar_safe(activation, QK_BLOCKS, q8);
    const inkling_q4_k_tensor_range view = {
        INKLING_GGML_TYPE_Q4_K, 2, {WIDTH, rows}, weight_bytes,
        0, rows, weight_bytes, weights,
    };
    if (status == 0) status = inkling_q4_k_project_range(&view, q8, QK_BLOCKS, output);
    if (status == 0 &&
        (fwrite(output, sizeof(*output), rows, stdout) != rows ||
         fwrite(q8, 1, sizeof(q8), stdout) != sizeof(q8))) status = 4;

    free(output);
    free(activation);
    free(weights);
    return status;
}
