#include "inkling_sigmoid.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ranges_overlap(const void *left, size_t left_size,
                          const void *right, size_t right_size) {
    const uintptr_t left_start = (uintptr_t) left;
    const uintptr_t right_start = (uintptr_t) right;
    if (left_size > UINTPTR_MAX - left_start ||
        right_size > UINTPTR_MAX - right_start) {
        return 1;
    }
    return left_start < right_start + right_size &&
           right_start < left_start + left_size;
}

int inkling_sigmoid_f32_apply(const float *input, uint64_t count, float *output) {
    if (input == NULL || output == NULL || count == 0 ||
        count > SIZE_MAX / sizeof(float)) {
        return 1;
    }
    const size_t bytes = (size_t) count * sizeof(float);
    if (ranges_overlap(input, bytes, output, bytes)) return 1;
    for (uint64_t i = 0; i < count; ++i) {
        if (!isfinite(input[i])) return 3;
    }

    float *temporary = (float *) malloc(bytes);
    if (temporary == NULL) return 2;
    for (uint64_t i = 0; i < count; ++i) {
        temporary[i] = 1.0f / (1.0f + expf(-input[i]));
    }
    memcpy(output, temporary, bytes);
    free(temporary);
    return 0;
}
