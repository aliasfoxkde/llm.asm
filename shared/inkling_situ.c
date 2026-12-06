#include "inkling_situ.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

int inkling_situ_activate(const float *merged_gate_up, uint64_t vector_count,
                          uint64_t gate_width, float beta, float linear_beta,
                          float *output) {
    if (!merged_gate_up || !output || vector_count == 0 || gate_width == 0 ||
        !isfinite(beta) || beta <= 0.0f || !isfinite(linear_beta) ||
        linear_beta < 0.0f ||
        gate_width > SIZE_MAX / (2u * sizeof(float)) ||
        vector_count > SIZE_MAX / (2u * gate_width * sizeof(float)) ||
        vector_count > SIZE_MAX / (gate_width * sizeof(float))) {
        return 1;
    }

    const uint64_t merged_width = gate_width * 2u;
    const uint64_t input_count = vector_count * merged_width;
    for (uint64_t index = 0; index < input_count; ++index) {
        if (!isfinite(merged_gate_up[index])) {
            return 1;
        }
    }

    for (uint64_t vector = 0; vector < vector_count; ++vector) {
        const float *gate = merged_gate_up + vector * merged_width;
        const float *up = gate + gate_width;
        float *result = output + vector * gate_width;
        for (uint64_t lane = 0; lane < gate_width; ++lane) {
            const float gate_value = gate[lane];
            const float gate_scaled = gate_value / beta;
            const float gate_tanh = tanhf(gate_scaled);
            const float gate_bounded = gate_tanh * beta;
            const float gate_sigmoid = 1.0f / (1.0f + expf(-gate_value));
            const float gate_activation = gate_bounded * gate_sigmoid;
            const float up_value = up[lane];
            const float up_activation = linear_beta > 0.0f
                ? linear_beta * tanhf(up_value / linear_beta)
                : up_value;
            result[lane] = gate_activation * up_activation;
        }
    }
    return 0;
}
