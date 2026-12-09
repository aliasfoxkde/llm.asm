#ifndef LLMA_INKLLING_SITU_H
#define LLMA_INKLLING_SITU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Apply the pinned Inkling2 SITU activation to contiguous merged gate/up
 * vectors. Each input vector is [gate_width gate values, gate_width up values].
 * linear_beta == 0 selects the source-defined unbounded up branch.
 */
int inkling_situ_activate(const float *merged_gate_up, uint64_t vector_count,
                          uint64_t gate_width, float beta, float linear_beta,
                          float *output);

#ifdef __cplusplus
}
#endif

#endif
