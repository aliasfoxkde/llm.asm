#ifndef LLMA_INKLLING_CONTROL_H
#define LLMA_INKLLING_CONTROL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Apply output = (cur - forget_gate * cur) + gain_gate * message.
 * Arrays are contiguous F32 [element_count]. Inputs may overlap output.
 * Output is unchanged if validation, arithmetic, or allocation fails.
 * Returns 0 on success, 1 for invalid input, 2 for allocation failure, and
 * 3 for non-finite input or intermediate/result overflow.
 */
int inkling_control_apply(const float *cur, const float *forget_gate,
                          const float *gain_gate, const float *message,
                          uint64_t element_count, float *output);

#ifdef __cplusplus
}
#endif

#endif
