#ifndef LLMA_INKLLING_STATE_H
#define LLMA_INKLLING_STATE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* F32 recurrent R-state storage. Initialize the struct to zero before init. */
typedef struct {
    float *data;
    size_t slots;
    size_t elements_per_slot;
    size_t rows_per_slot;
    size_t total_elements;
} inkling_r_state;

/* Returns 0 on success; nonzero on invalid dimensions, overflow, or OOM. */
int inkling_r_state_init(inkling_r_state *state, size_t slots,
                         size_t elements_per_slot, size_t rows_per_slot);

/* Returns the writable row for a slot and row index, or NULL if out of range. */
float *inkling_r_state_row(inkling_r_state *state, size_t slot, size_t row);

/* Clear one row, all rows for one slot, or the entire model state. */
int inkling_r_state_clear_row(inkling_r_state *state, size_t slot, size_t row);
int inkling_r_state_clear_slot(inkling_r_state *state, size_t slot);
int inkling_r_state_reset(inkling_r_state *state);
void inkling_r_state_destroy(inkling_r_state *state);

#ifdef __cplusplus
}
#endif

#endif
