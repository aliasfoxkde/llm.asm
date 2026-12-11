#include "inkling_f32_matvec.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

int main(void) {
    uint32_t rows = 0;
    uint32_t width = 0;
    uint64_t weight_bytes = 0;
    if (!read_exact(&rows, sizeof(rows)) || !read_exact(&width, sizeof(width)) ||
        !read_exact(&weight_bytes, sizeof(weight_bytes)) || rows == 0 || rows > 4096 ||
        width == 0 || width > 16384 || weight_bytes != (uint64_t)rows * width * sizeof(float))
        return 2;
    float *weights = malloc((size_t)weight_bytes);
    float *activation = malloc((size_t)width * sizeof(*activation));
    float *output = malloc((size_t)rows * sizeof(*output));
    if (!weights || !activation || !output ||
        !read_exact(weights, (size_t)weight_bytes) ||
        !read_exact(activation, (size_t)width * sizeof(*activation))) return 3;
    const int status = inkling_f32_matvec_apply(weights, activation, rows, width, output);
    if (status == 0 && fwrite(output, sizeof(*output), rows, stdout) != rows) return 4;
    free(output);
    free(activation);
    free(weights);
    return status;
}
