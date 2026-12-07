#include "inkling_bf16_runtime.h"

#include <limits.h>
#include <stddef.h>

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
extern int bf16_f32_matvec_batch8_sse2_safe(const uint16_t *matrix,
                                             const float *activations,
                                             uint64_t input_width, uint64_t row_count,
                                             float *outputs);
extern int bf16_f32_matvec_batch8_avx2_candidate(const uint16_t *matrix,
                                                  const float *activations,
                                                  uint64_t input_width, uint64_t row_count,
                                                  float *outputs) __attribute__((weak));
extern int bf16_f32_matvec_batch8_avx2_staged_candidate(const uint16_t *matrix,
                                                        const float *activations,
                                                        uint64_t input_width, uint64_t row_count,
                                                        float *outputs) __attribute__((weak));
extern int bf16_f32_matvec_batch8_avx2_nasm_candidate(const uint16_t *matrix,
                                                      const float *activations,
                                                      uint64_t input_width, uint64_t row_count,
                                                      float *outputs) __attribute__((weak));

int inkling_bf16_project_batch8_avx2_available(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
#else
    return 0;
#endif
}

int inkling_bf16_project_batch8_avx2_staged_available(void) {
    return bf16_f32_matvec_batch8_avx2_staged_candidate != NULL &&
           inkling_bf16_project_batch8_avx2_available();
}

int inkling_bf16_project_batch8_avx2_nasm_available(void) {
    return bf16_f32_matvec_batch8_avx2_nasm_candidate != NULL &&
           inkling_bf16_project_batch8_avx2_available();
}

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

int inkling_bf16_project_batch8_sse2(const inkling_bf16_tensor_range *view,
                                     const float *activations, uint64_t activation_count,
                                     float *outputs) {
    if (!valid_view(view, activations, activation_count, outputs)) return 1;
    return bf16_f32_matvec_batch8_sse2_safe(view->row_payload, activations,
                                             view->dimensions[0], view->row_count, outputs);
}

int inkling_bf16_project_batch8_avx2(const inkling_bf16_tensor_range *view,
                                     const float *activations, uint64_t activation_count,
                                     float *outputs) {
    if (!valid_view(view, activations, activation_count, outputs)) return 1;
    if (!bf16_f32_matvec_batch8_avx2_candidate ||
        !inkling_bf16_project_batch8_avx2_available()) return 2;
    return bf16_f32_matvec_batch8_avx2_candidate(view->row_payload, activations,
                                                  view->dimensions[0], view->row_count,
                                                  outputs);
}

int inkling_bf16_project_batch8_avx2_staged(const inkling_bf16_tensor_range *view,
                                            const float *activations,
                                            uint64_t activation_count,
                                            float *outputs) {
    if (!valid_view(view, activations, activation_count, outputs)) return 1;
    if (!inkling_bf16_project_batch8_avx2_staged_available()) return 2;
    return bf16_f32_matvec_batch8_avx2_staged_candidate(
        view->row_payload, activations, view->dimensions[0], view->row_count, outputs);
}

int inkling_bf16_project_batch8_avx2_nasm(const inkling_bf16_tensor_range *view,
                                          const float *activations,
                                          uint64_t activation_count,
                                          float *outputs) {
    if (!valid_view(view, activations, activation_count, outputs)) return 1;
    if (!bf16_f32_matvec_batch8_avx2_nasm_candidate ||
        !inkling_bf16_project_batch8_avx2_available()) return 2;
    return bf16_f32_matvec_batch8_avx2_nasm_candidate(
        view->row_payload, activations, view->dimensions[0], view->row_count, outputs);
}

static int project_batch(const inkling_bf16_tensor_range *view,
                         const float *activations, uint64_t activation_count,
                         uint64_t token_count, float *outputs, int allow_avx2) {
    if (!token_count || !valid_view(view, activations, activation_count, outputs) ||
        activation_count > UINT64_MAX / sizeof(float) ||
        view->row_count > UINT64_MAX / sizeof(float))
        return 1;

    const uint64_t activation_stride = activation_count * sizeof(float);
    const uint64_t output_stride = view->row_count * sizeof(float);
    if (token_count > UINT64_MAX / activation_stride ||
        token_count > UINT64_MAX / output_stride)
        return 1;
    const int use_avx2 = allow_avx2 &&
                         inkling_bf16_project_batch8_avx2_nasm_available();

    uint64_t token = 0;
    for (; token_count - token >= 8; token += 8) {
        const float *batch_input = (const float *)((const uint8_t *)activations +
                                                    token * activation_stride);
        float *batch_output = (float *)((uint8_t *)outputs + token * output_stride);
        const int status = use_avx2
            ? bf16_f32_matvec_batch8_avx2_nasm_candidate(
                  view->row_payload, batch_input, view->dimensions[0],
                  view->row_count, batch_output)
            : bf16_f32_matvec_batch8_sse2_safe(
                  view->row_payload, batch_input, view->dimensions[0],
                  view->row_count, batch_output);
        if (status != 0)
            return 1;
    }
    for (; token_count - token >= 4; token += 4) {
        const float *batch_input = (const float *)((const uint8_t *)activations +
                                                    token * activation_stride);
        float *batch_output = (float *)((uint8_t *)outputs + token * output_stride);
        if (bf16_f32_matvec_batch4_sse2_safe(view->row_payload, batch_input,
                                             view->dimensions[0], view->row_count,
                                             batch_output) != 0)
            return 1;
    }
    for (; token < token_count; ++token) {
        const float *activation = (const float *)((const uint8_t *)activations +
                                                   token * activation_stride);
        float *output = (float *)((uint8_t *)outputs + token * output_stride);
        if (bf16_f32_matvec_sse2_safe(view->row_payload, activation, view->dimensions[0],
                                      view->row_count, 0, view->row_count, output) != 0)
            return 1;
    }
    return 0;
}

int inkling_bf16_project_batch_sse2(const inkling_bf16_tensor_range *view,
                                    const float *activations, uint64_t activation_count,
                                    uint64_t token_count, float *outputs) {
    return project_batch(view, activations, activation_count, token_count, outputs, 0);
}

int inkling_bf16_project_batch(const inkling_bf16_tensor_range *view,
                               const float *activations, uint64_t activation_count,
                               uint64_t token_count, float *outputs) {
    return project_batch(view, activations, activation_count, token_count, outputs, 1);
}
