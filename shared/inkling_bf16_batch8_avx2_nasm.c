#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

extern int bf16_f32_matvec_batch8_avx2_nasm(const uint16_t *matrix,
                                             const float *feature_major_activations,
                                             uint64_t input_width, uint64_t row_count,
                                             float *outputs);

int bf16_f32_matvec_batch8_avx2_nasm_candidate(const uint16_t *matrix,
                                                const float *activations,
                                                uint64_t input_width,
                                                uint64_t row_count,
                                                float *outputs) {
    if (!matrix || !activations || !input_width || !row_count || !outputs ||
        input_width > UINT32_MAX || row_count > UINT32_MAX ||
        input_width > UINT64_MAX / row_count / sizeof(uint16_t) ||
        row_count > UINT64_MAX / sizeof(float) ||
        input_width > SIZE_MAX / (8 * sizeof(float)))
        return 1;

    const size_t activation_count = (size_t) input_width * 8;
    float *staged = (float *) malloc(activation_count * sizeof(float));
    if (!staged) return 3;

    for (uint64_t input = 0; input < input_width; ++input) {
        for (uint64_t token = 0; token < 8; ++token)
            staged[input * 8 + token] = activations[token * input_width + input];
    }

    const int result = bf16_f32_matvec_batch8_avx2_nasm(
        matrix, staged, input_width, row_count, outputs);
    free(staged);
    return result;
}
