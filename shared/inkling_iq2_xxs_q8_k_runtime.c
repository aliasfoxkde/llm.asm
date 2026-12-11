#include "inkling_iq2_xxs_q8_k_runtime.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern int iq2_xxs_dot_q8_k_scalar_safe(const void *iq2_row, const void *q8_blocks,
                                        uint64_t block_count, float *output);
extern int iq2_xxs_dot_q8_k_ssse3(const void *iq2_row, const void *q8_blocks,
                                  uint64_t block_count, float *output);

static int has_ssse3(void) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("ssse3") != 0;
#else
    return 0;
#endif
}

int inkling_iq2_xxs_runtime_has_ssse3(void) { return has_ssse3(); }

static int (*select_dot(inkling_iq2_xxs_isa isa))(const void *, const void *, uint64_t,
                                                   float *) {
    if (isa == INKLING_IQ2_XXS_ISA_AUTO)
        isa = has_ssse3() ? INKLING_IQ2_XXS_ISA_SSSE3 : INKLING_IQ2_XXS_ISA_SCALAR;
    if (isa == INKLING_IQ2_XXS_ISA_SCALAR) return iq2_xxs_dot_q8_k_scalar_safe;
    if (isa == INKLING_IQ2_XXS_ISA_SSSE3 && has_ssse3())
        return iq2_xxs_dot_q8_k_ssse3;
    return NULL;
}

/* PSIGNB leaves -128 unchanged; canonical Q8_K uses [-127, 127]. */
static int q8_k_has_negative_128(const void *q8_blocks, uint64_t block_count) {
    const uint8_t *blocks = q8_blocks;
    for (uint64_t block = 0; block < block_count; ++block) {
        const uint8_t *codes = blocks + block * INKLING_Q8_K_BLOCK_BYTES + sizeof(float);
        for (uint32_t i = 0; i < 256; ++i)
            if (codes[i] == 0x80) return 1;
    }
    return 0;
}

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
    return inkling_iq2_xxs_q8_k_row_dot_isa(iq2_row, q8_blocks, block_count, output,
                                            INKLING_IQ2_XXS_ISA_AUTO);
}

int inkling_iq2_xxs_q8_k_row_dot_isa(const void *iq2_row, const void *q8_blocks,
                                      uint64_t block_count, float *output,
                                      inkling_iq2_xxs_isa isa) {
    if (!iq2_row || !q8_blocks || !output || !block_count || block_count > UINT32_MAX ||
        block_count > SIZE_MAX / INKLING_IQ2_XXS_BLOCK_BYTES ||
        block_count > SIZE_MAX / INKLING_Q8_K_BLOCK_BYTES) return 1;
    int (*dot)(const void *, const void *, uint64_t, float *) = select_dot(isa);
    if (dot == iq2_xxs_dot_q8_k_ssse3 && q8_k_has_negative_128(q8_blocks, block_count))
        dot = iq2_xxs_dot_q8_k_scalar_safe;
    return dot ? dot(iq2_row, q8_blocks, block_count, output) : 1;
}

int inkling_iq2_xxs_project_range(const inkling_iq2_xxs_tensor_range *view,
                                   const void *q8_blocks, uint64_t q8_block_count,
                                   float *output) {
    return inkling_iq2_xxs_project_range_isa(view, q8_blocks, q8_block_count, output,
                                             INKLING_IQ2_XXS_ISA_AUTO);
}

int inkling_iq2_xxs_project_range_isa(const inkling_iq2_xxs_tensor_range *view,
                                       const void *q8_blocks, uint64_t q8_block_count,
                                       float *output, inkling_iq2_xxs_isa isa) {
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
    int (*dot)(const void *, const void *, uint64_t, float *) = select_dot(isa);
    if (!dot) return 1;
    if (dot == iq2_xxs_dot_q8_k_ssse3 &&
        q8_k_has_negative_128(q8_blocks, q8_block_count))
        dot = iq2_xxs_dot_q8_k_scalar_safe;
    const uint8_t *rows = (const uint8_t *)view->row_payload;
    for (uint64_t row = 0; row < view->row_count; ++row)
        if (dot(rows + row * row_bytes, q8_blocks, blocks_per_row, &output[row])) return 1;
    return 0;
}
