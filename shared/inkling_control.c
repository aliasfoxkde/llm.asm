#include "inkling_control.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int inkling_control_apply(const float *cur, const float *forget_gate,
                          const float *gain_gate, const float *message,
                          uint64_t element_count, float *output) {
    if (!cur || !forget_gate || !gain_gate || !message || !output ||
        element_count == 0 || element_count > SIZE_MAX / sizeof(float)) {
        return 1;
    }

    for (uint64_t i = 0; i < element_count; ++i) {
        if (!isfinite(cur[i]) || !isfinite(forget_gate[i]) ||
            !isfinite(gain_gate[i]) || !isfinite(message[i])) {
            return 3;
        }
    }

    const size_t bytes = (size_t) element_count * sizeof(float);
    float *temporary = (float *) malloc(bytes);
    if (!temporary) {
        return 2;
    }

    for (uint64_t i = 0; i < element_count; ++i) {
        volatile float forget_product = forget_gate[i] * cur[i];
        volatile float difference = cur[i] - forget_product;
        volatile float gain_product = gain_gate[i] * message[i];
        volatile float result = difference + gain_product;
        if (!isfinite(forget_product) || !isfinite(difference) ||
            !isfinite(gain_product) || !isfinite(result)) {
            free(temporary);
            return 3;
        }
        temporary[i] = result;
    }

    memcpy(output, temporary, bytes);
    free(temporary);
    return 0;
}
