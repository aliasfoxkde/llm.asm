#ifndef LLMA_INKLLING_STATE_MIX_INTERNAL_H
#define LLMA_INKLLING_STATE_MIX_INTERNAL_H

#include <stdint.h>

float inkling_state_mix_dot_avx2(const float *left, const float *right,
                                 uint64_t count);

#endif
