#include "../shared/inkling_state.h"

#include <stdint.h>
#include <stdio.h>

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static int test_pinned_zero_initialization_and_isolation(void) {
    inkling_r_state state = {0};
    size_t i;
    if (inkling_r_state_init(&state, 48, 19968, 1))
        return fail("pinned recurrent state allocation");
    if (state.total_elements != 958464 ||
        state.total_elements * sizeof(float) != 3833856)
        return fail("pinned recurrent allocation size");
    if (!inkling_r_state_init(&state, 1, 1, 1) || state.slots != 48)
        return fail("double initialization was accepted or damaged the owner");
    for (i = 0; i < state.total_elements; ++i) {
        if (state.data[i] != 0.0f) return fail("calloc did not zero every state element");
    }
    inkling_r_state_row(&state, 9, 0)[0] = 9.0f;
    inkling_r_state_row(&state, 27, 0)[0] = 27.0f;
    inkling_r_state_row(&state, 39, 0)[0] = 39.0f;
    if (inkling_r_state_clear_slot(&state, 27))
        return fail("clear one pass slot");
    if (inkling_r_state_row(&state, 9, 0)[0] != 9.0f ||
        inkling_r_state_row(&state, 27, 0)[0] != 0.0f ||
        inkling_r_state_row(&state, 39, 0)[0] != 39.0f)
        return fail("pass state was not isolated by slot");
    inkling_r_state_destroy(&state);
    if (state.data || state.slots || state.total_elements)
        return fail("destroy did not clear the owner descriptor");
    return 0;
}

static int test_rows_reset_and_bounds(void) {
    inkling_r_state state = {0};
    if (inkling_r_state_init(&state, 2, 8, 3)) return fail("multi-row allocation");
    inkling_r_state_row(&state, 0, 0)[0] = 1.0f;
    inkling_r_state_row(&state, 0, 1)[0] = 2.0f;
    inkling_r_state_row(&state, 1, 2)[0] = 3.0f;
    if (inkling_r_state_clear_row(&state, 0, 1) ||
        inkling_r_state_row(&state, 0, 0)[0] != 1.0f ||
        inkling_r_state_row(&state, 0, 1)[0] != 0.0f ||
        inkling_r_state_row(&state, 1, 2)[0] != 3.0f)
        return fail("row clear modified unrelated state");
    if (inkling_r_state_clear_slot(&state, 1) ||
        inkling_r_state_row(&state, 1, 2)[0] != 0.0f ||
        inkling_r_state_row(&state, 0, 0)[0] != 1.0f)
        return fail("slot clear modified unrelated state");
    if (inkling_r_state_row(&state, 2, 0) != NULL ||
        inkling_r_state_row(&state, 0, 3) != NULL ||
        inkling_r_state_clear_row(&state, 2, 0) == 0 ||
        inkling_r_state_clear_slot(&state, 2) == 0)
        return fail("out-of-range state access was accepted");
    if (inkling_r_state_reset(&state) || inkling_r_state_row(&state, 0, 0)[0] != 0.0f)
        return fail("full state reset");
    inkling_r_state_destroy(&state);
    return 0;
}

static int test_invalid_dimensions_and_overflow(void) {
    inkling_r_state state = {0};
    if (!inkling_r_state_init(&state, 0, 1, 1) || state.data)
        return fail("zero dimensions accepted");
    if (!inkling_r_state_init(&state, SIZE_MAX, 2, 1) || state.data)
        return fail("allocation overflow accepted");
    if (!inkling_r_state_init(&state, 1, SIZE_MAX, 1) || state.data)
        return fail("byte-size overflow accepted");
    return 0;
}

int main(void) {
    if (test_pinned_zero_initialization_and_isolation() ||
        test_rows_reset_and_bounds() || test_invalid_dimensions_and_overflow()) return 1;
    puts("Inkling recurrent F32 state owner: PASS");
    return 0;
}
