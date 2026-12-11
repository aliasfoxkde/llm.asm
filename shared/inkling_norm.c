#include "inkling_norm.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int checked_count(uint64_t row_count, uint64_t row_width,
                         uint64_t *element_count, size_t *byte_count) {
    if (row_count == 0 || row_width == 0 || row_width > UINT64_MAX / row_count) {
        return 0;
    }
    *element_count = row_count * row_width;
    if (*element_count > SIZE_MAX / sizeof(float)) {
        return 0;
    }
    *byte_count = (size_t) *element_count * sizeof(float);
    return 1;
}

int inkling_rms_norm_apply(const float *input, uint64_t row_count,
                           uint64_t row_width, float epsilon, float *output) {
    uint64_t element_count = 0;
    size_t byte_count = 0;
    if (!input || !output || !isfinite(epsilon) || epsilon < 0.0f ||
        !checked_count(row_count, row_width, &element_count, &byte_count)) {
        return 1;
    }
    for (uint64_t i = 0; i < element_count; ++i) {
        if (!isfinite(input[i])) {
            return 3;
        }
    }

    float *temporary = (float *) malloc(byte_count);
    if (!temporary) {
        return 2;
    }
    for (uint64_t row = 0; row < row_count; ++row) {
        const float *source = input + row * row_width;
        double sum = 0.0;
        for (uint64_t lane = 0; lane < row_width; ++lane) {
            const float square = source[lane] * source[lane];
            if (!isfinite(square)) {
                free(temporary);
                return 3;
            }
            sum += (double) square;
        }
        const float mean = (float) (sum / (double) row_width);
        const float scale = 1.0f / sqrtf(mean + epsilon);
        if (!isfinite(mean) || !isfinite(scale) || scale <= 0.0f) {
            free(temporary);
            return 3;
        }
        float *destination = temporary + row * row_width;
        for (uint64_t lane = 0; lane < row_width; ++lane) {
            volatile float result = source[lane] * scale;
            if (!isfinite(result)) {
                free(temporary);
                return 3;
            }
            destination[lane] = result;
        }
    }
    memcpy(output, temporary, byte_count);
    free(temporary);
    return 0;
}

int inkling_norm_weight_apply(const float *normalized, const float *weight,
                              uint64_t element_count, uint64_t row_width,
                              float *output) {
    if (!normalized || !weight || !output || element_count == 0 || row_width == 0 ||
        element_count % row_width != 0 || element_count > SIZE_MAX / sizeof(float)) {
        return 1;
    }
    for (uint64_t i = 0; i < element_count; ++i) {
        if (!isfinite(normalized[i])) {
            return 3;
        }
    }
    for (uint64_t i = 0; i < row_width; ++i) {
        if (!isfinite(weight[i])) {
            return 3;
        }
    }

    const size_t byte_count = (size_t) element_count * sizeof(float);
    float *temporary = (float *) malloc(byte_count);
    if (!temporary) {
        return 2;
    }
    for (uint64_t i = 0; i < element_count; ++i) {
        volatile float result = normalized[i] * weight[i % row_width];
        if (!isfinite(result)) {
            free(temporary);
            return 3;
        }
        temporary[i] = result;
    }
    memcpy(output, temporary, byte_count);
    free(temporary);
    return 0;
}
