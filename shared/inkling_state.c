#include "inkling_state.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int multiply_size(size_t left, size_t right, size_t *result) {
    if (left != 0 && right > SIZE_MAX / left) return 0;
    *result = left * right;
    return 1;
}

int inkling_r_state_init(inkling_r_state *state, size_t slots,
                         size_t elements_per_slot, size_t rows_per_slot) {
    size_t rows, elements, bytes;
    float *data;
    if (!state || state->data || !slots || !elements_per_slot || !rows_per_slot)
        return 1;
    if (!multiply_size(slots, rows_per_slot, &rows) ||
        !multiply_size(rows, elements_per_slot, &elements) ||
        !multiply_size(elements, sizeof(float), &bytes)) return 2;
    data = (float *)calloc(1, bytes);
    if (!data) return 3;
    state->data = data;
    state->slots = slots;
    state->elements_per_slot = elements_per_slot;
    state->rows_per_slot = rows_per_slot;
    state->total_elements = elements;
    return 0;
}

float *inkling_r_state_row(inkling_r_state *state, size_t slot, size_t row) {
    size_t index;
    if (!state || !state->data || slot >= state->slots || row >= state->rows_per_slot)
        return NULL;
    index = (slot * state->rows_per_slot + row) * state->elements_per_slot;
    return state->data + index;
}

int inkling_r_state_clear_row(inkling_r_state *state, size_t slot, size_t row) {
    float *data = inkling_r_state_row(state, slot, row);
    if (!data) return 1;
    memset(data, 0, state->elements_per_slot * sizeof(float));
    return 0;
}

int inkling_r_state_clear_slot(inkling_r_state *state, size_t slot) {
    size_t row;
    if (!state || !state->data || slot >= state->slots) return 1;
    for (row = 0; row < state->rows_per_slot; ++row) {
        if (inkling_r_state_clear_row(state, slot, row)) return 2;
    }
    return 0;
}

int inkling_r_state_reset(inkling_r_state *state) {
    if (!state || !state->data || !state->total_elements) return 1;
    memset(state->data, 0, state->total_elements * sizeof(float));
    return 0;
}

void inkling_r_state_destroy(inkling_r_state *state) {
    if (!state) return;
    free(state->data);
    memset(state, 0, sizeof(*state));
}
