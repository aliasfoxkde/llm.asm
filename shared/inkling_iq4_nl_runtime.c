#include "inkling_iq4_nl_runtime.h"

#include <math.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern int iq4_nl_dot_q8_0_scalar_safe(const void *iq4_row, const void *q8_0_blocks,
                                       uint64_t nblocks, float *output);

int inkling_iq4_nl_project_range(const inkling_iq4_nl_tensor_range *view,
                                  const void *q8_0_blocks, uint64_t q8_0_block_count,
                                  float *output) {
    if (!view || !view->row_payload || !q8_0_blocks || !output ||
        view->ggml_type_id != INKLING_GGML_TYPE_IQ4_NL || view->rank != 2 ||
        !view->dimensions[0] || !view->dimensions[1] || view->dimensions[0] % 32 ||
        !view->row_count || view->first_row >= view->dimensions[1] ||
        view->row_count > view->dimensions[1] - view->first_row)
        return 1;
    const uint64_t nblocks = view->dimensions[0] / 32;
    if (!nblocks || nblocks > UINT32_MAX || q8_0_block_count != nblocks ||
        nblocks > UINT64_MAX / INKLING_IQ4_NL_BLOCK_BYTES ||
        nblocks > UINT64_MAX / INKLING_Q8_0_BLOCK_BYTES) return 1;
    const uint64_t row_bytes = nblocks * INKLING_IQ4_NL_BLOCK_BYTES;
    if (view->dimensions[1] > UINT64_MAX / row_bytes ||
        view->tensor_byte_size != view->dimensions[1] * row_bytes ||
        view->row_count > UINT64_MAX / row_bytes ||
        view->payload_byte_size != view->row_count * row_bytes) return 1;
    const uint8_t *rows = (const uint8_t *)view->row_payload;
    for (uint64_t row = 0; row < view->row_count; ++row)
        if (iq4_nl_dot_q8_0_scalar_safe(rows + row * row_bytes, q8_0_blocks,
                                         nblocks, &output[row])) return 1;
    return 0;
}

int inkling_iq4_nl_quantize_q8_0(const float *input, uint64_t element_count,
                                  void *output, uint64_t output_capacity) {
    if (!input || !output || !element_count || element_count % 32 ||
        element_count > SIZE_MAX / sizeof(float)) return 1;
    const uint64_t nblocks = element_count / 32;
    if (nblocks > SIZE_MAX / INKLING_Q8_0_BLOCK_BYTES ||
        output_capacity != nblocks * INKLING_Q8_0_BLOCK_BYTES) return 1;
    const uint8_t *source = (const uint8_t *)input;
    uint8_t *packed = (uint8_t *)output;
    for (uint64_t block = 0; block < nblocks; ++block) {
        float values[32];
        float amax = 0.0f;
        memcpy(values, source + block * 32 * sizeof(float), sizeof(values));
        for (uint32_t i = 0; i < 32; ++i) {
            if (!isfinite(values[i])) return 1;
            const float absolute = fabsf(values[i]);
            if (absolute > amax) amax = absolute;
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        union { uint16_t bits; _Float16 value; } half;
        half.value = (_Float16)d;
        uint8_t *out = packed + block * INKLING_Q8_0_BLOCK_BYTES;
        out[0] = (uint8_t)half.bits;
        out[1] = (uint8_t)(half.bits >> 8);
        for (uint32_t i = 0; i < 32; ++i) {
            long q = lroundf(values[i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[2 + i] = (uint8_t)(int8_t)q;
        }
    }
    return 0;
}
