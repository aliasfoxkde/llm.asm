#include "inkling_state_mix.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int output_ranges_overlap(const void *left, size_t left_bytes,
                                 const void *right, size_t right_bytes) {
    const uintptr_t left_start = (uintptr_t) left;
    const uintptr_t right_start = (uintptr_t) right;
    if (left_bytes > UINTPTR_MAX - left_start || right_bytes > UINTPTR_MAX - right_start) {
        return 1;
    }
    return left_start < right_start + right_bytes &&
           right_start < left_start + left_bytes;
}

int inkling_state_mix_apply(const float *normalized_stack, const float *query,
                            uint64_t token_count, uint64_t state_count,
                            uint64_t embedding_width, float *scaled_scores,
                            float *probabilities, float *mixed_output) {
    if (!normalized_stack || !query || !scaled_scores || !probabilities ||
        !mixed_output || token_count == 0 || state_count == 0 ||
        embedding_width == 0 || state_count > UINT64_MAX / token_count ||
        token_count * state_count > SIZE_MAX / sizeof(float) ||
        embedding_width > UINT64_MAX / state_count ||
        token_count > UINT64_MAX / (state_count * embedding_width) ||
        token_count * embedding_width > SIZE_MAX / sizeof(float)) {
        return 1;
    }
    const uint64_t score_count = token_count * state_count;
    const uint64_t output_count = token_count * embedding_width;
    const uint64_t stack_count = score_count * embedding_width;
    const size_t score_bytes = (size_t) score_count * sizeof(float);
    const size_t output_bytes = (size_t) output_count * sizeof(float);
    if (output_ranges_overlap(scaled_scores, score_bytes, probabilities, score_bytes) ||
        output_ranges_overlap(scaled_scores, score_bytes, mixed_output, output_bytes) ||
        output_ranges_overlap(probabilities, score_bytes, mixed_output, output_bytes)) {
        return 1;
    }

    for (uint64_t i = 0; i < stack_count; ++i) {
        if (!isfinite(normalized_stack[i])) return 3;
    }
    for (uint64_t i = 0; i < embedding_width; ++i) {
        if (!isfinite(query[i])) return 3;
    }

    float *temporary_scores = (float *) malloc(score_bytes);
    float *temporary_probabilities = (float *) malloc(score_bytes);
    float *temporary_output = (float *) malloc(output_bytes);
    if (!temporary_scores || !temporary_probabilities || !temporary_output) {
        free(temporary_scores);
        free(temporary_probabilities);
        free(temporary_output);
        return 2;
    }

    const double scale = 1.0 / sqrt((double) embedding_width);
    for (uint64_t token = 0; token < token_count; ++token) {
        float maximum = -INFINITY;
        for (uint64_t state = 0; state < state_count; ++state) {
            const uint64_t base = (token * state_count + state) * embedding_width;
            double dot = 0.0;
            for (uint64_t lane = 0; lane < embedding_width; ++lane) {
                dot += (double) normalized_stack[base + lane] * (double) query[lane];
            }
            const float score = (float) (dot * scale);
            if (!isfinite(score)) {
                free(temporary_scores);
                free(temporary_probabilities);
                free(temporary_output);
                return 3;
            }
            temporary_scores[token * state_count + state] = score;
            if (score > maximum) maximum = score;
        }

        double exponential_sum = 0.0;
        for (uint64_t state = 0; state < state_count; ++state) {
            const uint64_t index = token * state_count + state;
            const float exponential = expf(temporary_scores[index] - maximum);
            if (!isfinite(exponential)) {
                free(temporary_scores);
                free(temporary_probabilities);
                free(temporary_output);
                return 3;
            }
            temporary_probabilities[index] = exponential;
            exponential_sum += (double) exponential;
        }
        if (!isfinite(exponential_sum) || exponential_sum <= 0.0) {
            free(temporary_scores);
            free(temporary_probabilities);
            free(temporary_output);
            return 3;
        }
        for (uint64_t state = 0; state < state_count; ++state) {
            const uint64_t index = token * state_count + state;
            temporary_probabilities[index] =
                (float) ((double) temporary_probabilities[index] / exponential_sum);
        }
    }

    for (uint64_t token = 0; token < token_count; ++token) {
        for (uint64_t lane = 0; lane < embedding_width; ++lane) {
            double sum = 0.0;
            for (uint64_t state = 0; state < state_count; ++state) {
                const uint64_t stack_index =
                    (token * state_count + state) * embedding_width + lane;
                const uint64_t probability_index = token * state_count + state;
                sum += (double) temporary_probabilities[probability_index] *
                       (double) normalized_stack[stack_index];
            }
            const float result = (float) sum;
            if (!isfinite(result)) {
                free(temporary_scores);
                free(temporary_probabilities);
                free(temporary_output);
                return 3;
            }
            temporary_output[token * embedding_width + lane] = result;
        }
    }

    memcpy(scaled_scores, temporary_scores, score_bytes);
    memcpy(probabilities, temporary_probabilities, score_bytes);
    memcpy(mixed_output, temporary_output, output_bytes);
    free(temporary_scores);
    free(temporary_probabilities);
    free(temporary_output);
    return 0;
}
