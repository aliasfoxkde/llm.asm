#include "../shared/inkling_conv.h"

#include <math.h>
#include <stdio.h>

static int near(float actual, float expected) {
    return fabsf(actual - expected) < 1e-5f;
}

int main(void) {
    inkling_r_state state = {0};
    const float current[4] = {3.0f, 30.0f, 4.0f, 40.0f};
    const float kernel[6] = {0.5f, -1.0f, 2.0f, 1.0f, 0.0f, 0.1f};
    const float dynamic[12] = {
        0.1f, 0.2f, -0.3f, 0.2f, -0.1f, 0.05f,
        0.5f, -0.25f, 0.1f, 1.0f, 0.25f, -0.5f
    };
    const float divisor = sqrtf(7.0f);
    float output[4] = {0};
    float *row;
    int failed = 0;
    if (inkling_r_state_init(&state, 2, 8, 1) != 0) return 1;
    row = inkling_r_state_row(&state, 0, 0);
    row[0] = 99.0f; row[1] = 98.0f;
    row[2] = 1.0f; row[3] = 2.0f;
    row[4] = 10.0f; row[5] = 20.0f;
    row[6] = 77.0f; row[7] = 76.0f;
    if (inkling_conv_apply(&state, 0, 0, 1, 2, 2, 2, 2,
                           current, kernel, dynamic, output) != 0) failed = 1;
    if (!near(output[0], 7.9f / divisor) || !near(output[1], 47.5f / divisor) ||
        !near(output[2], 11.45f / divisor) || !near(output[3], 101.5f / divisor)) failed = 1;
    if (!near(row[0], 99.0f) || !near(row[1], 98.0f) ||
        !near(row[2], 3.0f) || !near(row[3], 4.0f) ||
        !near(row[4], 30.0f) || !near(row[5], 40.0f) ||
        !near(row[6], 77.0f) || !near(row[7], 76.0f)) failed = 1;
    if (inkling_r_state_row(&state, 1, 0)[2] != 0.0f) failed = 1;
    if (inkling_r_state_clear_slot(&state, 0) != 0) failed = 1;
    row[2] = 1.0f; row[3] = 2.0f;
    row[4] = 10.0f; row[5] = 20.0f;
    if (inkling_conv_apply(&state, 0, 0, 1, 2, 2, 2, 1,
                           current, kernel, NULL, output) != 0) failed = 1;
    if (!near(output[0], 3.75f) || !near(output[1], 21.5f) ||
        !near(output[2], 5.0f) || !near(output[3], 32.0f)) failed = 1;
    if (inkling_conv_apply(&state, 0, 0, 7, 2, 2, 2, 1,
                           current, kernel, dynamic, output) == 0) failed = 1;
    if (inkling_conv_apply(&state, 0, 0, 0, 2, 2, 2, 3,
                           current, kernel, dynamic, output) == 0) failed = 1;
    if (inkling_conv_apply(&state, 0, 0, 0, 2, 2, 2, 1,
                           current, kernel, dynamic, output) != 0) failed = 1;
    inkling_r_state_destroy(&state);
    if (failed) return 1;
    puts("P1.191 Inkling scalar convolution/state tests passed");
    return 0;
}
