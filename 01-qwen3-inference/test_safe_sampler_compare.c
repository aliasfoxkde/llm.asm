#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern uint64_t argmax_f32(const float *x, uint64_t n);
extern uint64_t argmax_f32_scalar_safe(const float *x, uint64_t n);
extern uint64_t sample_top_p(float *logits, float *probs, uint64_t vocab,
                             float temperature, float top_p,
                             uint64_t *rng_state);
extern uint64_t sample_top_p_scalar_safe(float *logits, float *probs,
                                         uint64_t vocab, float temperature,
                                         float top_p, uint64_t *rng_state);

static uint32_t random_state = UINT32_C(0x5a17c9e3);
static uint32_t next_u32(void) {
    uint32_t x = random_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    random_state = x;
    return x;
}

int main(void) {
    static const unsigned vocab_sizes[] = {1, 2, 7, 8, 31, 64, 127, 512};
    static const float temperatures[] = {0.35f, 0.7f, 1.0f, 1.5f};
    static const float top_ps[] = {0.2f, 0.5f, 0.9f, 0.99999f, 1.0f};
    float logits[512], safe_probs[512], avx_probs[512];

    for (unsigned trial = 0; trial < 128; ++trial) {
        const unsigned n = vocab_sizes[trial % (sizeof(vocab_sizes) / sizeof(vocab_sizes[0]))];
        for (unsigned i = 0; i < n; ++i)
            logits[i] = ((int)(next_u32() % 20001) - 10000) * 0.003f;
        if (trial % 7 == 0 && n > 3) logits[1] = logits[3] = 50.0f;
        if (argmax_f32_scalar_safe(logits, n) != argmax_f32(logits, n)) {
            fprintf(stderr, "argmax mismatch at trial=%u vocab=%u\n", trial, n);
            return 1;
        }
        for (unsigned t = 0; t < sizeof(temperatures) / sizeof(temperatures[0]); ++t) {
            for (unsigned p = 0; p < sizeof(top_ps) / sizeof(top_ps[0]); ++p) {
                const float temperature = temperatures[t];
                const float top_p = top_ps[p];
                uint64_t safe_rng = UINT64_C(0x123456789abcdef) + trial * 131 + t * 17 + p;
                uint64_t avx_rng = safe_rng;
                const uint64_t safe_id = sample_top_p_scalar_safe(
                    logits, safe_probs, n, temperature, top_p, &safe_rng);
                const uint64_t avx_id = sample_top_p(
                    logits, avx_probs, n, temperature, top_p, &avx_rng);
                if (safe_id != avx_id || safe_rng != avx_rng) {
                    fprintf(stderr, "sample mismatch trial=%u vocab=%u temp=%g top_p=%g safe=%llu avx=%llu\n",
                            trial, n, temperature, top_p,
                            (unsigned long long)safe_id, (unsigned long long)avx_id);
                    return 1;
                }
                for (unsigned i = 0; i < n; ++i) {
                    if (!isfinite(safe_probs[i]) ||
                        fabsf(safe_probs[i] - avx_probs[i]) > 3e-6f) {
                        fprintf(stderr, "probability mismatch trial=%u vocab=%u index=%u\n",
                                trial, n, i);
                        return 1;
                    }
                }
            }
        }
    }
    puts("scalar argmax/sampling matched AVX2 reference across 128 trials");
    return 0;
}
