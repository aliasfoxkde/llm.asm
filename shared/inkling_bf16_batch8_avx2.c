#include <immintrin.h>
#include <stdint.h>

/* Isolated target function: callers must pass the runtime AVX2 feature gate. */
__attribute__((target("avx2")))
int bf16_f32_matvec_batch8_avx2_candidate(const uint16_t *matrix,
                                          const float *activations,
                                          uint64_t input_width,
                                          uint64_t row_count,
                                          float *outputs) {
    if (!matrix || !activations || !input_width || !row_count || !outputs ||
        input_width > UINT32_MAX || row_count > UINT32_MAX ||
        input_width > UINT64_MAX / row_count / sizeof(uint16_t) ||
        row_count > UINT64_MAX / sizeof(float))
        return 1;

    const uint64_t weight_row_stride = input_width * sizeof(uint16_t);
    const uint64_t output_stride = row_count * sizeof(float);
    float token_results[8];
    const __m256i lsb_mask = _mm256_set1_epi32(1);
    const __m256i rne_bias = _mm256_set1_epi32(0x7fff);
    const __m256i high_mask = _mm256_set1_epi32((int) 0xffff0000u);

    for (uint64_t row = 0; row < row_count; ++row) {
        __m256 accumulator = _mm256_setzero_ps();
        const uint16_t *weights = (const uint16_t *)
            ((const uint8_t *) matrix + row * weight_row_stride);
        for (uint64_t input = 0; input < input_width; ++input) {
            const __m256 activation = _mm256_set_ps(
                activations[7 * input_width + input], activations[6 * input_width + input],
                activations[5 * input_width + input], activations[4 * input_width + input],
                activations[3 * input_width + input], activations[2 * input_width + input],
                activations[input_width + input], activations[input]);
            __m256i rounded = _mm256_castps_si256(activation);
            const __m256i tie = _mm256_and_si256(_mm256_srli_epi32(rounded, 16), lsb_mask);
            rounded = _mm256_add_epi32(rounded, rne_bias);
            rounded = _mm256_add_epi32(rounded, tie);
            rounded = _mm256_and_si256(rounded, high_mask);
            const uint32_t weight_bits = (uint32_t) weights[input] << 16;
            const __m256 weight = _mm256_castsi256_ps(
                _mm256_set1_epi32((int) weight_bits));
            accumulator = _mm256_add_ps(
                accumulator, _mm256_mul_ps(weight, _mm256_castsi256_ps(rounded)));
        }
        _mm256_storeu_ps(token_results, accumulator);
        for (uint64_t token = 0; token < 8; ++token) {
            float *token_output = (float *) ((uint8_t *) outputs + token * output_stride);
            token_output[row] = token_results[token];
        }
    }
    _mm256_zeroupper();
    return 0;
}
