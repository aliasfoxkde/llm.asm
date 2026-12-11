#include "inkling_iq4_xs_runtime.h"

#include <cpuid.h>
#include <stdint.h>

extern int iq4_xs_dot_q8_k_scalar_safe(const void *iq4_xs_row,
                                        const void *q8_k_blocks,
                                        uint64_t nblocks, float *output);
extern int iq4_xs_dot_q8_k_sse41_safe(const void *iq4_xs_row,
                                      const void *q8_k_blocks,
                                      uint64_t nblocks, float *output);

typedef int (*iq4_xs_dot_fn)(const void *, const void *, uint64_t, float *);

static int cpu_has_sse41(void) {
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    const unsigned int required = bit_SSSE3 | bit_SSE4_1;
    return __get_cpuid(1, &eax, &ebx, &ecx, &edx) && (ecx & required) == required;
}

int inkling_iq4_xs_project_range(const inkling_iq4_xs_tensor_range *view,
                                 const void *q8_k_blocks,
                                 uint64_t q8_k_block_count, float *output) {
    if (!view || !view->row_payload || !q8_k_blocks || !output ||
        view->ggml_type_id != INKLING_GGML_TYPE_IQ4_XS || view->rank != 2 ||
        !view->dimensions[0] || !view->dimensions[1] || view->dimensions[0] % 256 ||
        !view->row_count || view->first_row >= view->dimensions[1] ||
        view->row_count > view->dimensions[1] - view->first_row)
        return 1;

    const uint64_t nblocks = view->dimensions[0] / 256;
    if (!nblocks || nblocks > UINT32_MAX || q8_k_block_count != nblocks ||
        nblocks > UINT64_MAX / INKLING_IQ4_XS_BLOCK_BYTES ||
        nblocks > UINT64_MAX / INKLING_Q8_K_BLOCK_BYTES)
        return 1;

    const uint64_t row_bytes = nblocks * INKLING_IQ4_XS_BLOCK_BYTES;
    if (view->dimensions[1] > UINT64_MAX / row_bytes ||
        view->tensor_byte_size != view->dimensions[1] * row_bytes ||
        view->row_count > UINT64_MAX / row_bytes ||
        view->payload_byte_size != view->row_count * row_bytes)
        return 1;

    const uint8_t *rows = (const uint8_t *)view->row_payload;
    const iq4_xs_dot_fn dot =
        cpu_has_sse41() ? iq4_xs_dot_q8_k_sse41_safe : iq4_xs_dot_q8_k_scalar_safe;
    for (uint64_t row = 0; row < view->row_count; ++row) {
        const uint64_t global_row = view->first_row + row;
        if (global_row > UINT64_MAX / row_bytes ||
            dot(rows + row * row_bytes, q8_k_blocks, nblocks, &output[row]))
            return 1;
    }
    return 0;
}
