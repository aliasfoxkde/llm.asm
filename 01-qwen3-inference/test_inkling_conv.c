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
    const inkling_conv_role roles[4] = {
        INKLING_CONV_ATTN_K, INKLING_CONV_ATTN_V,
        INKLING_CONV_ATTN_POST, INKLING_CONV_FFN_POST
    };
    const size_t expected_offsets[4] = {0, 2, 4, 6};
    inkling_conv_slice slices[4];
    inkling_conv_visit visit;
    size_t role_index;
    int failed = 0;
    if (inkling_r_state_init(&state, 2, 16, 1) != 0) return 1;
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
    for (role_index = 0; role_index < 4; ++role_index) {
        const float *taps;
        if (inkling_conv_slice_init(&slices[role_index], roles[role_index],
                                    2, 2, 2) != 0 ||
            slices[role_index].channel_offset != expected_offsets[role_index] ||
            slices[role_index].channel_count != 2) failed = 1;
        taps = role_index < 2 ? dynamic : NULL;
        if (inkling_conv_apply_slice(&state, 0, 0, &slices[role_index], 2,
                role_index < 2 ? 2 : 1, current, kernel, taps, output) != 0) failed = 1;
    }
    {
        inkling_conv_slice forged = slices[2];
        const size_t model_offsets[4] = {0, 1024, 2048, 4352};
        const size_t model_counts[4] = {1024, 1024, 2304, 2304};
        forged.channel_offset = 0;
        if (inkling_conv_apply_slice(&state, 0, 0, &forged, 2, 1,
                current, kernel, NULL, output) == 0) failed = 1;
        if (inkling_conv_apply_slice(&state, 0, 0, &slices[2], 2, 1,
                current, kernel, dynamic, output) == 0) failed = 1;
        if (inkling_conv_apply_slice(&state, 0, 0, &slices[0], 2, 0,
                current, kernel, dynamic, output) == 0) failed = 1;
        if (inkling_conv_slice_init(&forged, (inkling_conv_role)99,
                2, 2, 2) == 0) failed = 1;
        if (inkling_conv_slice_init(&forged, INKLING_CONV_FFN_POST,
                (size_t)-1, 2, 2) == 0) failed = 1;
        for (role_index = 0; role_index < 4; ++role_index) {
            if (inkling_conv_slice_init(&forged, roles[role_index],
                    1024, 2304, 3) != 0 ||
                forged.channel_offset != model_offsets[role_index] ||
                forged.channel_count != model_counts[role_index]) failed = 1;
        }
    }
    if (inkling_conv_visit_init(&visit, 24, 6, 18, 3, 6, 0, 6, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) != 0 || visit.state_slot != 6) failed = 1;
    if (inkling_conv_visit_init(&visit, 24, 6, 18, 3, 6, 1, 24, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) != 0 || visit.state_slot != 24) failed = 1;
    if (inkling_conv_visit_init(&visit, 24, 6, 18, 3, 6, 2, 36, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) != 0 || visit.state_slot != 36) failed = 1;
    if (inkling_conv_visit_init(&visit, 24, 6, 18, 3, 5, 0, 5, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) != 0 || visit.state_slot != 5) failed = 1;
    if (inkling_conv_visit_init(&visit, 24, 6, 18, 3, 18, 0, 18, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) != 0 || visit.state_slot != 18) failed = 1;
    if (inkling_conv_visit_init(&visit, 24, 6, 18, 3, 5, 1, 5, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) == 0) failed = 1;
    if (inkling_conv_visit_init(&visit, 24, 6, 18, 3, 18, 1, 18, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) == 0) failed = 1;
    if (inkling_conv_visit_init(&visit, 24, 6, 18, 3, 6, 1, 6, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) == 0) failed = 1;
    if (inkling_conv_visit_init(&visit, 2, 0, 2, 1, 1, 0, 1, 0,
            INKLING_CONV_ATTN_K, 2, 2, 2) != 0 ||
        inkling_conv_apply_visit(&state, &visit, 0, 2, 1,
            current, kernel, NULL, output) != 0) failed = 1;
    if (inkling_conv_apply_visit(&state, &visit, 0, 2, 2,
            current, kernel, dynamic, output) == 0) failed = 1;
    visit.state_slot = 0;
    if (inkling_conv_apply_visit(&state, &visit, 0, 2, 1,
            current, kernel, NULL, output) == 0) failed = 1;
    if (inkling_conv_visit_init(&visit, 2, 0, 2, 1, 1, 0, 1, 1,
            INKLING_CONV_ATTN_K, 2, 2, 2) != 0 ||
        inkling_conv_apply_visit(&state, &visit, 0, 2, 2,
            current, kernel, dynamic, output) != 0) failed = 1;
    if (inkling_conv_apply_visit(&state, &visit, 0, 2, 1,
            current, kernel, NULL, output) == 0) failed = 1;
    inkling_r_state_destroy(&state);
    if (failed) return 1;
    puts("P1.191/P1.197/P1.198 Inkling convolution slice/visit tests passed");
    return 0;
}
