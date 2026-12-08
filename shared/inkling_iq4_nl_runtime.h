#ifndef LLMA_INKLLING_IQ4_NL_RUNTIME_H
#define LLMA_INKLLING_IQ4_NL_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { INKLING_GGML_TYPE_IQ4_NL = 20, INKLING_IQ4_NL_BLOCK_BYTES = 18,
       INKLING_Q8_0_BLOCK_BYTES = 34 };

typedef enum {
    INKLING_IQ4_NL_ISA_AUTO = 0,
    INKLING_IQ4_NL_ISA_SCALAR = 1,
    INKLING_IQ4_NL_ISA_SSSE3 = 2
} inkling_iq4_nl_isa;

int inkling_iq4_nl_runtime_has_ssse3(void);

typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2];
    uint64_t tensor_byte_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t payload_byte_size;
    const void *row_payload;
} inkling_iq4_nl_tensor_range;

/* This is a per-expert rank-2 view. The caller validates the rank-3 parent
 * tensor identity and expert slice offset before creating the view. */
int inkling_iq4_nl_project_range(const inkling_iq4_nl_tensor_range *view,
                                  const void *q8_0_blocks, uint64_t q8_0_block_count,
                                  float *output);
int inkling_iq4_nl_project_range_isa(const inkling_iq4_nl_tensor_range *view,
                                      const void *q8_0_blocks, uint64_t q8_0_block_count,
                                      float *output, inkling_iq4_nl_isa isa);

/* Baseline-safe source-compatible Q8_0 activation packing (32 values/block). */
int inkling_iq4_nl_quantize_q8_0(const float *input, uint64_t element_count,
                                  void *output, uint64_t output_capacity);

#ifdef __cplusplus
}
#endif

#endif
