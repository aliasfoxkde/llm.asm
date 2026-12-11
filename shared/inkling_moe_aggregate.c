#include "inkling_moe_aggregate.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

static int mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

int inkling_moe_weighted_aggregate(const float *route_outputs,
    const float *applied_weights, const int32_t *expert_ids,
    uint64_t token_count, uint64_t selection_count, uint64_t expert_count,
    uint64_t output_width, float *output) {
    uint64_t slots, route_values, output_values;
    if (!route_outputs || !applied_weights || !expert_ids || !output ||
        !token_count || !selection_count || !expert_count || !output_width ||
        expert_count > INT32_MAX ||
        !mul_u64(token_count, selection_count, &slots) ||
        !mul_u64(slots, output_width, &route_values) ||
        !mul_u64(token_count, output_width, &output_values) ||
        route_values > SIZE_MAX / sizeof(float) ||
        output_values > SIZE_MAX / sizeof(float)) return 1;

    for (uint64_t slot = 0; slot < slots; ++slot) {
        if (expert_ids[slot] < -1 ||
            (expert_ids[slot] >= 0 && (uint64_t)expert_ids[slot] >= expert_count) ||
            !isfinite(applied_weights[slot])) return 1;
    }
    for (uint64_t i = 0; i < route_values; ++i)
        if (!isfinite(route_outputs[i])) return 1;

    float *result = calloc((size_t)output_values, sizeof(float));
    if (!result) return 2;
    for (uint64_t token = 0; token < token_count; ++token) {
        for (uint64_t channel = 0; channel < output_width; ++channel) {
            float sum = 0.0f;
            int have_value = 0;
            for (uint64_t selection = 0; selection < selection_count; ++selection) {
                const uint64_t slot = token * selection_count + selection;
                if (expert_ids[slot] < 0) continue;
                volatile float weighted = route_outputs[slot * output_width + channel] *
                                          applied_weights[slot];
                if (!isfinite(weighted)) {
                    free(result);
                    return 1;
                }
                if (!have_value) {
                    sum = weighted;
                    have_value = 1;
                } else {
                    sum = sum + weighted;
                    if (!isfinite(sum)) {
                        free(result);
                        return 1;
                    }
                }
            }
            result[token * output_width + channel] = sum;
        }
    }
    for (uint64_t i = 0; i < output_values; ++i) output[i] = result[i];
    free(result);
    return 0;
}
