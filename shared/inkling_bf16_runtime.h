#ifndef LLMA_INKLLING_BF16_RUNTIME_H
#define LLMA_INKLLING_BF16_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { INKLING_GGML_TYPE_BF16 = 30 };

typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2]; /* GGUF order: input width, output rows */
    uint64_t tensor_byte_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t payload_byte_size;
    const uint16_t *row_payload;
} inkling_bf16_tensor_range;

/* Apply the baseline x86-64 SSE2 BF16 x BF16 projection to bounded matrix rows. */
int inkling_bf16_project_range(const inkling_bf16_tensor_range *view,
                               const float *activation, uint64_t activation_count,
                               float *output);

/* Scalar reference implementation, available for fallback and parity checks. */
int inkling_bf16_project_range_scalar(const inkling_bf16_tensor_range *view,
                                     const float *activation, uint64_t activation_count,
                                     float *output);

int inkling_bf16_project_range_sse2(const inkling_bf16_tensor_range *view,
                                    const float *activation, uint64_t activation_count,
                                    float *output);

/* Project four token-major activation rows while reusing each BF16 weight. */
int inkling_bf16_project_batch4_sse2(const inkling_bf16_tensor_range *view,
                                     const float *activations, uint64_t activation_count,
                                     float *outputs);

/* Experimental eight-token variant for direct parity and performance evaluation. */
int inkling_bf16_project_batch8_sse2(const inkling_bf16_tensor_range *view,
                                     const float *activations, uint64_t activation_count,
                                     float *outputs);

/* Experimental AVX2 path. Returns 2 when the host cannot execute AVX2. */
int inkling_bf16_project_batch8_avx2(const inkling_bf16_tensor_range *view,
                                     const float *activations, uint64_t activation_count,
                                     float *outputs);
int inkling_bf16_project_batch8_avx2_available(void);
int inkling_bf16_project_batch8_avx2_staged_available(void);
int inkling_bf16_project_batch8_avx2_nasm_available(void);
int inkling_bf16_project_batch8_avx2_staged(const inkling_bf16_tensor_range *view,
                                            const float *activations,
                                            uint64_t activation_count,
                                            float *outputs);
int inkling_bf16_project_batch8_avx2_nasm(const inkling_bf16_tensor_range *view,
                                          const float *activations,
                                          uint64_t activation_count,
                                          float *outputs);

/* Project any positive token count, using batch8, batch4, then SSE2 remainder groups. */
int inkling_bf16_project_batch_sse2(const inkling_bf16_tensor_range *view,
                                    const float *activations, uint64_t activation_count,
                                    uint64_t token_count, float *outputs);

/* Runtime-dispatched variable batch: staged AVX2 batch8 when safe, then SSE2. */
int inkling_bf16_project_batch(const inkling_bf16_tensor_range *view,
                               const float *activations, uint64_t activation_count,
                               uint64_t token_count, float *outputs);

#ifdef __cplusplus
}
#endif

#endif
