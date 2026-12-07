#include "inkling_iq2_xxs_q8_k_runtime.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern int iq2_xxs_dot_q8_k_scalar_safe(const void *iq2_row, const void *q8_blocks,
                                        uint64_t block_count, float *output);

int inkling_iq2_xxs_quantize_q8_k(const float *input, uint64_t element_count,
                                   void *output, uint64_t output_capacity) {
    if (!input || !output || !element_count || element_count % 256 ||
        element_count > SIZE_MAX / sizeof(float)) return 1;
    const uint64_t blocks = element_count / 256;
    if (blocks > SIZE_MAX / INKLING_Q8_K_BLOCK_BYTES ||
        output_capacity != blocks * INKLING_Q8_K_BLOCK_BYTES) return 1;
    const float *values = input;
    uint8_t *packed = output;
    for (uint64_t block = 0; block < blocks; ++block) {
        const float *source = values + block * 256;
        float amax = 0.0f;
        float signed_max = 0.0f;
        for (uint32_t i = 0; i < 256; ++i) {
            if (!isfinite(source[i])) return 1;
            const float magnitude = fabsf(source[i]);
            if (magnitude > amax) { amax = magnitude; signed_max = source[i]; }
        }
        uint8_t *destination = packed + block * INKLING_Q8_K_BLOCK_BYTES;
        int8_t codes[256];
        if (amax == 0.0f) {
            memset(destination, 0, INKLING_Q8_K_BLOCK_BYTES);
            continue;
        }
        const float inverse_scale = -127.0f / signed_max;
        const float scale = 1.0f / inverse_scale;
        memcpy(destination, &scale, sizeof(scale));
        for (uint32_t i = 0; i < 256; ++i) {
            const float scaled = source[i] * inverse_scale;
            const float lower = floorf(scaled);
            const float fraction = scaled - lower;
            long code = (long)lower;
            if (fraction > 0.5f || (fraction == 0.5f && code % 2 != 0)) ++code;
            if (code > 127) code = 127;
            if (code < -127) code = -127;
            codes[i] = (int8_t)code;
        }
        memcpy(destination + 4, codes, sizeof(codes));
        for (uint32_t group = 0; group < 16; ++group) {
            int32_t sum = 0;
            for (uint32_t i = 0; i < 16; ++i) sum += codes[group * 16 + i];
            const int16_t block_sum = (int16_t)sum;
            memcpy(destination + 260 + group * sizeof(block_sum), &block_sum, sizeof(block_sum));
        }
    }
    return 0;
}

int inkling_iq2_xxs_q8_k_row_dot(const void *iq2_row, const void *q8_blocks,
                                  uint64_t block_count, float *output) {
    if (!iq2_row || !q8_blocks || !output || !block_count || block_count > UINT32_MAX ||
        block_count > SIZE_MAX / INKLING_IQ2_XXS_BLOCK_BYTES ||
        block_count > SIZE_MAX / INKLING_Q8_K_BLOCK_BYTES) return 1;
    return iq2_xxs_dot_q8_k_scalar_safe(iq2_row, q8_blocks, block_count, output);
}

int inkling_iq2_xxs_project_range(const inkling_iq2_xxs_tensor_range *view,
                                   const void *q8_blocks, uint64_t q8_block_count,
                                   float *output) {
    if (!view || !view->row_payload || !q8_blocks || !output ||
        view->ggml_type_id != INKLING_GGML_TYPE_IQ2_XXS || view->rank != 2 ||
        !view->dimensions[0] || !view->dimensions[1] || view->dimensions[0] % 256 ||
        !view->row_count || view->first_row >= view->dimensions[1] ||
        view->row_count > view->dimensions[1] - view->first_row) return 1;
    const uint64_t blocks_per_row = view->dimensions[0] / 256;
    if (!blocks_per_row || blocks_per_row > UINT32_MAX || q8_block_count != blocks_per_row ||
        blocks_per_row > UINT64_MAX / INKLING_IQ2_XXS_BLOCK_BYTES) return 1;
    const uint64_t row_bytes = blocks_per_row * INKLING_IQ2_XXS_BLOCK_BYTES;
    if (view->dimensions[1] > UINT64_MAX / row_bytes ||
        view->tensor_byte_size != view->dimensions[1] * row_bytes ||
        view->row_count > UINT64_MAX / row_bytes ||
        view->payload_byte_size != view->row_count * row_bytes) return 1;
    const uint8_t *rows = (const uint8_t *)view->row_payload;
    for (uint64_t row = 0; row < view->row_count; ++row)
        if (inkling_iq2_xxs_q8_k_row_dot(rows + row * row_bytes, q8_blocks,
                                          blocks_per_row, &output[row])) return 1;
    return 0;
}
