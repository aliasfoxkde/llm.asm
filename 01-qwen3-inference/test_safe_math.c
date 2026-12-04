#include <math.h>
#include <stdint.h>
#include <stdio.h>

extern float fast_expf_scalar_safe(float x);
extern void rope_apply_scalar_safe(float *vec, const float *cosine,
                                   const float *sine, uint64_t heads,
                                   uint64_t head_dim);
extern void rmsnorm_scalar_safe(float *out, const float *x, const float *w,
                                uint64_t n, float eps);
extern void softmax_scalar_safe(float *x, uint64_t n);
extern void silu_mul_scalar_safe(float *gate, const float *up, uint64_t n);
extern void vec_add_scalar_safe(float *dst, const float *src, uint64_t n);

static uint32_t rng_state = UINT32_C(0x51a1a5e5);

static uint32_t next_u32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static int check(float x) {
    const float clamped = x < -87.33654f ? -INFINITY
                        : x > 88.37626f ? 88.37626f : x;
    const float expected = isinf(clamped) ? 0.0f : expf(clamped);
    const float actual = fast_expf_scalar_safe(x);
    const float error = fabsf(actual - expected);
    const float scale = fmaxf(fabsf(expected), 1.0e-30f);
    if (!isfinite(actual) || error / scale > 2.0e-6f) {
        fprintf(stderr, "x=%g actual=%.9g expected=%.9g rel=%g\n",
                x, actual, expected, error / scale);
        return 1;
    }
    return 0;
}

static int near(float actual, double expected, double tolerance) {
    return isfinite(actual) && fabs((double)actual - expected) <= tolerance;
}

static int test_vector_primitives(void) {
    float rope[] = {-0.25f, 0.5f, 1.25f, 2.0f, -0.75f, 0.125f, 3.0f, -2.0f,
                    -1.0f, 0.75f, 0.5f, -3.0f, 1.5f, 2.5f, -0.25f, 0.875f};
    const float original[16] = {-0.25f, 0.5f, 1.25f, 2.0f, -0.75f, 0.125f, 3.0f, -2.0f,
                                -1.0f, 0.75f, 0.5f, -3.0f, 1.5f, 2.5f, -0.25f, 0.875f};
    const float cs[4] = {1.0f, 0.75f, 0.0f, -0.5f};
    const float sn[4] = {0.0f, 0.25f, 1.0f, 0.5f};
    rope_apply_scalar_safe(rope, cs, sn, 2, 8);
    for (unsigned h = 0; h < 2; ++h) {
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned base = h * 8;
            const double x1 = original[base + i];
            const double x2 = original[base + 4 + i];
            if (!near(rope[base + i], x1 * cs[i] - x2 * sn[i], 1e-6) ||
                !near(rope[base + 4 + i], x2 * cs[i] + x1 * sn[i], 1e-6)) {
                fprintf(stderr, "scalar RoPE mismatch head=%u dim=%u got=(%g,%g) expected=(%g,%g)\n",
                        h, i, rope[base + i], rope[base + 4 + i],
                        x1 * cs[i] - x2 * sn[i], x2 * cs[i] + x1 * sn[i]);
                return 1;
            }
        }
    }

    float x[128], w[128], rms[128];
    double square_sum = 0.0;
    for (unsigned i = 0; i < 128; ++i) {
        x[i] = (float)((int)(i % 23) - 11) * 0.17f;
        w[i] = 0.7f + (float)(i % 9) * 0.03f;
        square_sum += (double)x[i] * x[i];
    }
    const double inv_rms = 1.0 / sqrt(square_sum / 128.0 + 1e-6);
    rmsnorm_scalar_safe(rms, x, w, 128, 1e-6f);
    for (unsigned i = 0; i < 128; ++i) {
        if (!near(rms[i], (double)x[i] * inv_rms * w[i], 2e-6)) {
            fprintf(stderr, "scalar RMSNorm mismatch at %u\n", i);
            return 1;
        }
    }

    float logits[37];
    double sum = 0.0;
    for (unsigned i = 0; i < 37; ++i) {
        logits[i] = (float)((int)(i % 11) - 5) * 2.25f;
        sum += exp((double)logits[i] - 11.25);
    }
    softmax_scalar_safe(logits, 37);
    for (unsigned i = 0; i < 37; ++i) {
        const double expected = exp((double)((int)(i % 11) - 5) * 2.25 - 11.25) / sum;
        if (!near(logits[i], expected, 2e-7)) {
            fprintf(stderr, "scalar softmax mismatch at %u\n", i);
            return 1;
        }
    }

    float gate[19] = {-150.0f, -90.0f, -20.0f, -5.0f, -1.0f, 0.0f, 1.0f,
                      5.0f, 20.0f, 90.0f, 150.0f, -0.001f, 0.001f, -50.0f,
                      50.0f, -100.0f, 2.5f, -2.5f, 0.75f};
    float up[19], gate_original[19];
    for (unsigned i = 0; i < 19; ++i) {
        up[i] = (float)((int)(i % 7) - 3) * 0.4f;
        gate_original[i] = gate[i];
    }
    silu_mul_scalar_safe(gate, up, 19);
    for (unsigned i = 0; i < 19; ++i) {
        const double g = gate_original[i];
        const double sigmoid = g >= 0.0 ? 1.0 / (1.0 + exp(-g))
                                         : exp(g) / (1.0 + exp(g));
        if (!near(gate[i], g * sigmoid * up[i], 2e-6)) {
            fprintf(stderr, "scalar SiLU mismatch at %u\n", i);
            return 1;
        }
    }

    float dst[37], src[37];
    for (unsigned i = 0; i < 37; ++i) {
        dst[i] = (float)i * 0.125f;
        src[i] = (float)(36 - i) * -0.0625f;
    }
    vec_add_scalar_safe(dst, src, 37);
    for (unsigned i = 0; i < 37; ++i) {
        if (dst[i] != (float)i * 0.125f + (float)(36 - i) * -0.0625f) {
            fprintf(stderr, "scalar vector-add mismatch at %u\n", i);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    static const float cases[] = {
        -120.0f, -88.0f, -87.33655f, -87.33654f, -50.0f, -10.0f,
        -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 5.0f, 10.0f,
        20.0f, 50.0f, 80.0f, 88.37626f, 100.0f,
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        if (check(cases[i])) return 1;
    if (fast_expf_scalar_safe(-INFINITY) != 0.0f ||
        !isfinite(fast_expf_scalar_safe(INFINITY)) ||
        !isnan(fast_expf_scalar_safe(NAN))) {
        fputs("safe exp infinity/NaN behavior mismatch\n", stderr);
        return 1;
    }

    for (unsigned i = 0; i < 100000; ++i) {
        const float unit = (float)(next_u32() >> 8) / 16777215.0f;
        const float x = -87.33654f + unit * (88.37626f + 87.33654f);
        if (check(x)) return 1;
    }
    if (test_vector_primitives()) return 1;
    puts("safe scalar math: 19 exp edge cases + infinity/NaN + 100000 deterministic samples + RoPE/RMSNorm/softmax/SiLU/add passed");
    return 0;
}
