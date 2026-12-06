#include <stdint.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

__attribute__((target("avx2,fma")))
float inkling_f32_dot_avx2(const float *left, const float *right,
                           uint64_t count) {
    const uint64_t vector_end = count & ~(uint64_t) 7;
    __m256 accumulator = _mm256_setzero_ps();
    for (uint64_t index = 0; index < vector_end; index += 8) {
        const __m256 x = _mm256_loadu_ps(left + index);
        const __m256 y = _mm256_loadu_ps(right + index);
        accumulator = _mm256_fmadd_ps(x, y, accumulator);
    }
    const __m128 halves = _mm_add_ps(
        _mm256_extractf128_ps(accumulator, 1),
        _mm256_castps256_ps128(accumulator));
    const __m128 high_pairs = _mm_add_ps(
        halves, _mm_movehl_ps(halves, halves));
    const float sum_f32 = _mm_cvtss_f32(
        _mm_add_ss(high_pairs, _mm_movehdup_ps(high_pairs)));
    double sum = sum_f32;
    for (uint64_t index = vector_end; index < count; ++index) {
        sum += (double) (left[index] * right[index]);
    }
    return (float) sum;
}
#else
float inkling_f32_dot_avx2(const float *left, const float *right,
                           uint64_t count) {
    double sum = 0.0;
    for (uint64_t i = 0; i < count; ++i) {
        sum += (double) left[i] * (double) right[i];
    }
    return (float) sum;
}
#endif
