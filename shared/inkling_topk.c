#include "inkling_topk.h"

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

int inkling_topk_f32(const float *scores, uint64_t row_count,
                     uint64_t column_count, uint64_t k, int32_t *indices) {
    if (scores == NULL || indices == NULL || row_count == 0 ||
        column_count == 0 || k == 0 || k > column_count ||
        column_count > INT32_MAX || row_count > SIZE_MAX / column_count ||
        row_count * column_count > SIZE_MAX / sizeof(float) ||
        row_count > SIZE_MAX / k || row_count * k > SIZE_MAX / sizeof(int32_t)) {
        return 1;
    }
    const size_t input_bytes = (size_t) (row_count * column_count) * sizeof(float);
    const size_t output_bytes = (size_t) (row_count * k) * sizeof(int32_t);
    if (ranges_overlap(scores, input_bytes, indices, output_bytes)) return 1;

    for (uint64_t i = 0; i < row_count * column_count; ++i) {
        if (!isfinite(scores[i])) return 3;
    }

    int32_t *temporary = (int32_t *) malloc(output_bytes);
    float *best_scores = (float *) malloc((size_t) k * sizeof(float));
    if (temporary == NULL || best_scores == NULL) {
        free(temporary);
        free(best_scores);
        return 2;
    }

    for (uint64_t row = 0; row < row_count; ++row) {
        uint64_t filled = 0;
        for (uint64_t column = 0; column < column_count; ++column) {
            const float score = scores[row * column_count + column];
            uint64_t position = 0;
            while (position < filled && score <= best_scores[position]) {
                ++position;
            }
            if (position >= k) continue;
            const uint64_t limit = filled < k ? filled : k - 1;
            for (uint64_t move = limit; move > position; --move) {
                best_scores[move] = best_scores[move - 1];
                temporary[row * k + move] = temporary[row * k + move - 1];
            }
            best_scores[position] = score;
            temporary[row * k + position] = (int32_t) column;
            if (filled < k) ++filled;
        }
    }

    memcpy(indices, temporary, output_bytes);
    free(best_scores);
    free(temporary);
    return 0;
}
