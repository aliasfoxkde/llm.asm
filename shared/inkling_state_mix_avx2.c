#include "inkling_state_mix_internal.h"

#include <stdint.h>
#include <math.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

__attribute__((target("avx2,fma")))
float inkling_state_mix_dot_avx2(const float *left, const float *right,
                                 uint64_t count) {
    const uint64_t vector_end = count & ~(uint64_t) 31;
    __m256 accumulators[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps(),
    };
    for (uint64_t index = 0; index < vector_end; index += 32) {
        for (uint64_t part = 0; part < 4; ++part) {
            const uint64_t offset = index + part * 8;
            const __m256 x = _mm256_loadu_ps(left + offset);
            const __m256 y = _mm256_loadu_ps(right + offset);
            accumulators[part] = _mm256_fmadd_ps(x, y, accumulators[part]);
        }
    }
    accumulators[0] = _mm256_add_ps(accumulators[0], accumulators[2]);
    accumulators[1] = _mm256_add_ps(accumulators[1], accumulators[3]);
    accumulators[0] = _mm256_add_ps(accumulators[0], accumulators[1]);
    const __m128 halves = _mm_add_ps(
        _mm256_castps256_ps128(accumulators[0]),
        _mm256_extractf128_ps(accumulators[0], 1));
    const __m128 pairs = _mm_hadd_ps(halves, halves);
    float sum = _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
    for (uint64_t index = vector_end; index < count; ++index) {
        sum = fmaf(left[index], right[index], sum);
    }
    return sum;
}
#else
float inkling_state_mix_dot_avx2(const float *left, const float *right,
                                 uint64_t count) {
    double sum = 0.0;
    for (uint64_t index = 0; index < count; ++index) {
        sum += (double) (left[index] * right[index]);
    }
    return (float) sum;
}
#endif
