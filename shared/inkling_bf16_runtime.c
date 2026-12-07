#include "inkling_bf16_runtime.h"

#include <limits.h>

extern int bf16_f32_matvec_scalar_safe(const uint16_t *matrix, const float *activation,
                                        uint64_t input_width, uint64_t total_rows,
                                        uint64_t first_row, uint64_t row_count,
                                        float *output);
extern int bf16_f32_matvec_sse2_safe(const uint16_t *matrix, const float *activation,
                                      uint64_t input_width, uint64_t total_rows,
                                      uint64_t first_row, uint64_t row_count,
                                      float *output);
extern int bf16_f32_matvec_batch4_sse2_safe(const uint16_t *matrix,
                                             const float *activations,
                                             uint64_t input_width, uint64_t row_count,
                                             float *outputs);

static int valid_view(const inkling_bf16_tensor_range *view, const float *activation,
                      uint64_t activation_count, float *output) {
    if (!view || !view->row_payload || !activation || !output ||
        view->ggml_type_id != INKLING_GGML_TYPE_BF16 || view->rank != 2 ||
        !view->dimensions[0] || !view->dimensions[1] || !view->row_count ||
        activation_count != view->dimensions[0] ||
        view->first_row >= view->dimensions[1] ||
        view->row_count > view->dimensions[1] - view->first_row ||
        view->dimensions[0] > UINT64_MAX / sizeof(uint16_t) ||
        view->dimensions[0] > UINT32_MAX || view->row_count > UINT32_MAX)
        return 0;

    const uint64_t row_bytes = view->dimensions[0] * sizeof(uint16_t);
    return view->dimensions[1] <= UINT64_MAX / row_bytes &&
           view->tensor_byte_size == view->dimensions[1] * row_bytes &&
           view->row_count <= UINT64_MAX / row_bytes &&
           view->payload_byte_size == view->row_count * row_bytes;
}

int inkling_bf16_project_range(const inkling_bf16_tensor_range *view,
                               const float *activation, uint64_t activation_count,
                               float *output) {
    return inkling_bf16_project_range_sse2(view, activation, activation_count, output);
}

int inkling_bf16_project_range_scalar(const inkling_bf16_tensor_range *view,
                                      const float *activation, uint64_t activation_count,
                                      float *output) {
    if (!valid_view(view, activation, activation_count, output)) return 1;
    return bf16_f32_matvec_scalar_safe(view->row_payload, activation,
                                        view->dimensions[0], view->row_count,
                                        0, view->row_count, output);
}

int inkling_bf16_project_range_sse2(const inkling_bf16_tensor_range *view,
                                    const float *activation, uint64_t activation_count,
                                    float *output) {
    if (!valid_view(view, activation, activation_count, output)) return 1;
    return bf16_f32_matvec_sse2_safe(view->row_payload, activation,
                                      view->dimensions[0], view->row_count,
                                      0, view->row_count, output);
}

int inkling_bf16_project_batch4_sse2(const inkling_bf16_tensor_range *view,
                                     const float *activations, uint64_t activation_count,
                                     float *outputs) {
    if (!valid_view(view, activations, activation_count, outputs)) return 1;
    return bf16_f32_matvec_batch4_sse2_safe(view->row_payload, activations,
                                             view->dimensions[0], view->row_count, outputs);
}
