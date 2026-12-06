#include "inkling_f32_matvec.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

int inkling_f32_matvec_apply(const float *matrix, const float *vector,
                             uint64_t row_count, uint64_t column_count,
                             float *output) {
    if (!matrix || !vector || !output || row_count == 0 || column_count == 0 ||
        row_count > SIZE_MAX / sizeof(float) ||
        column_count > SIZE_MAX / sizeof(float) ||
        row_count > SIZE_MAX / column_count ||
        row_count * column_count > SIZE_MAX / sizeof(float)) {
        return 1;
    }

    const uint64_t matrix_count = row_count * column_count;
    for (uint64_t i = 0; i < matrix_count; ++i) {
        if (!isfinite(matrix[i])) {
            return 3;
        }
    }
    for (uint64_t i = 0; i < column_count; ++i) {
        if (!isfinite(vector[i])) {
            return 3;
        }
    }

    float *temporary = (float *) malloc((size_t) row_count * sizeof(float));
    if (!temporary) {
        return 2;
    }
    for (uint64_t row = 0; row < row_count; ++row) {
        double sum = 0.0;
        for (uint64_t column = 0; column < column_count; ++column) {
            const double product =
                (double) matrix[row * column_count + column] *
                (double) vector[column];
            const double next = sum + product;
            if (!isfinite(product) || !isfinite(next)) {
                free(temporary);
                return 3;
            }
            sum = next;
        }
        temporary[row] = (float) sum;
        if (!isfinite(temporary[row])) {
            free(temporary);
            return 3;
        }
    }
    memcpy(output, temporary, (size_t) row_count * sizeof(float));
    free(temporary);
    return 0;
}
