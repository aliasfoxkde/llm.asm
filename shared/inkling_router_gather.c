#include "inkling_router_gather.h"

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

int inkling_router_gather_f32(const float *probabilities,
                              const int32_t *expert_ids,
                              uint64_t row_count, uint64_t expert_count,
                              uint64_t top_k, float *gathered_weights) {
    if (probabilities == NULL || expert_ids == NULL || gathered_weights == NULL ||
        row_count == 0 || expert_count == 0 || top_k == 0 || top_k > expert_count ||
        row_count > SIZE_MAX / expert_count ||
        row_count * expert_count > SIZE_MAX / sizeof(float) ||
        row_count > SIZE_MAX / top_k ||
        row_count * top_k > SIZE_MAX / sizeof(float) ||
        row_count * top_k > SIZE_MAX / sizeof(int32_t) ||
        expert_count > INT32_MAX) {
        return 1;
    }

    const size_t probability_bytes =
        (size_t) (row_count * expert_count) * sizeof(float);
    const size_t id_bytes = (size_t) (row_count * top_k) * sizeof(int32_t);
    const size_t output_bytes = (size_t) (row_count * top_k) * sizeof(float);
    if (ranges_overlap(probabilities, probability_bytes,
                       gathered_weights, output_bytes) ||
        ranges_overlap(expert_ids, id_bytes, gathered_weights, output_bytes)) {
        return 1;
    }

    for (uint64_t i = 0; i < row_count * expert_count; ++i) {
        if (!isfinite(probabilities[i])) return 3;
    }
    for (uint64_t i = 0; i < row_count * top_k; ++i) {
        if (expert_ids[i] < 0 || (uint64_t) expert_ids[i] >= expert_count) return 4;
    }

    float *temporary = (float *) malloc(output_bytes);
    if (temporary == NULL) return 2;
    for (uint64_t row = 0; row < row_count; ++row) {
        for (uint64_t position = 0; position < top_k; ++position) {
            const uint64_t id_index = row * top_k + position;
            temporary[id_index] = probabilities[
                row * expert_count + (uint64_t) expert_ids[id_index]
            ];
        }
    }

    memcpy(gathered_weights, temporary, output_bytes);
    free(temporary);
    return 0;
}
