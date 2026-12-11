#include "inkling_q5_k_runtime.h"

#include <stddef.h>

extern int q5_k_matvec_q8_k_scalar_safe(const void *q5_matrix, const void *q8_blocks,
                                         uint64_t nblocks, uint64_t total_rows,
                                         uint64_t first_row, uint64_t row_count,
                                         float *output);

int inkling_q5_k_project_range(const inkling_q5_k_tensor_range *view,
                               const void *q8_blocks, uint64_t q8_block_count,
                               float *output) {
    if (!view || !view->row_payload || !q8_blocks || !output ||
        view->ggml_type_id != INKLING_GGML_TYPE_Q5_K || view->rank != 2 ||
        !view->dimensions[0] || !view->dimensions[1] ||
        view->dimensions[0] % 256 != 0 || !view->row_count ||
        view->first_row >= view->dimensions[1] ||
        view->row_count > view->dimensions[1] - view->first_row)
        return 1;

    const uint64_t nblocks = view->dimensions[0] / 256;
    if (!nblocks || nblocks > UINT32_MAX || q8_block_count != nblocks ||
        nblocks > UINT64_MAX / INKLING_Q5_K_BLOCK_BYTES)
        return 1;
    const uint64_t row_bytes = nblocks * INKLING_Q5_K_BLOCK_BYTES;
    if (view->dimensions[1] > UINT64_MAX / row_bytes ||
        view->tensor_byte_size != view->dimensions[1] * row_bytes ||
        view->row_count > UINT64_MAX / row_bytes ||
        view->payload_byte_size != view->row_count * row_bytes)
        return 1;

    return q5_k_matvec_q8_k_scalar_safe(view->row_payload, q8_blocks, nblocks,
                                        view->row_count, 0, view->row_count, output);
}
