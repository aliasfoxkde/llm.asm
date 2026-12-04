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
extern float dot_f32_scalar_safe(const float *a, const float *b, uint64_t n);
extern void saxpy_f32_scalar_safe(float *dst, const float *src, uint64_t n,
                                  float alpha);
extern uint64_t argmax_f32_scalar_safe(const float *x, uint64_t n);
struct DoublePair { double sin_value, cos_value; };
extern struct DoublePair fast_sincos_f64_safe(double angle);
extern void test_fast_sincosf(float angle, float *sin_out, float *cos_out);
extern double log_f64_safe(double x);
extern double exp_f64_safe(double x);
extern void init_rope_freqs_safe(double *out, uint64_t head_dim, float theta);
extern void yarn_adjust_safe(double *freq, uint64_t head_dim, float theta,
                             float factor, uint32_t original_context);
extern void compute_rope_cs_safe(float *cos_out, float *sin_out,
                                 const double *inv_freq, uint64_t half_dim,
                                 uint64_t position);
extern double rope_mscale_safe;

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
    float dot_a[129], dot_b[129], saxpy_dst[129], saxpy_src[129];
    float dot_expected = 0.0f;
    for (unsigned i = 0; i < 129; ++i) {
        dot_a[i] = (float)((int)(i % 17) - 8) * 0.125f;
        dot_b[i] = (float)((int)(i % 13) - 6) * 0.2f;
        saxpy_dst[i] = dot_a[i];
        saxpy_src[i] = dot_b[i];
        dot_expected += dot_a[i] * dot_b[i];
    }
    if (!near(dot_f32_scalar_safe(dot_a, dot_b, 129), dot_expected, 2e-6)) {
        fputs("scalar attention dot mismatch\n", stderr);
        return 1;
    }
    saxpy_f32_scalar_safe(saxpy_dst, saxpy_src, 129, 0.375f);
    for (unsigned i = 0; i < 129; ++i) {
        if (!near(saxpy_dst[i], (double)dot_a[i] + 0.375 * dot_b[i], 2e-7)) {
            fprintf(stderr, "scalar attention saxpy mismatch at %u\n", i);
            return 1;
        }
    }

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
    const float tied[] = {-2.0f, 4.0f, 9.0f, 9.0f, 0.0f};
    if (argmax_f32_scalar_safe(tied, 5) != 2) {
        fputs("scalar argmax did not preserve first-index ties\n", stderr);
        return 1;
    }
    return 0;
}

static int test_transcendentals_and_rope(void) {
    static const double trig_cases[] = {
        -10000000.0, -12345.67, -4096.0, -M_PI, -M_PI_2, -0.1,
        0.0, 0.1, M_PI_2, M_PI, 4096.0, 12345.67, 10000000.0,
    };
    for (unsigned i = 0; i < sizeof(trig_cases) / sizeof(trig_cases[0]); ++i) {
        const struct DoublePair got = fast_sincos_f64_safe(trig_cases[i]);
        if (fabs(got.sin_value - sin(trig_cases[i])) > 3e-14 ||
            fabs(got.cos_value - cos(trig_cases[i])) > 3e-14) {
            fprintf(stderr, "scalar f64 sincos mismatch at %g: ds=%.3g dc=%.3g\n",
                    trig_cases[i], got.sin_value - sin(trig_cases[i]),
                    got.cos_value - cos(trig_cases[i]));
            return 1;
        }
    }
    for (unsigned i = 0; i < sizeof(trig_cases) / sizeof(trig_cases[0]); ++i) {
        const float x = (float)trig_cases[i];
        float sine, cosine;
        test_fast_sincosf(x, &sine, &cosine);
        if (fabsf(sine - sinf(x)) > 2e-6f ||
            fabsf(cosine - cosf(x)) > 2e-6f) {
            fprintf(stderr, "scalar f32 sincos mismatch at %g: ds=%g dc=%g\n",
                    x, sine - sinf(x), cosine - cosf(x));
            return 1;
        }
    }

    static const double log_inputs[] = {1e-300, 1e-100, 1e-12, 0.125, 0.5,
                                        1.0, 2.0, 100.0, 1e100, 1e300};
    for (unsigned i = 0; i < sizeof(log_inputs) / sizeof(log_inputs[0]); ++i) {
        const double actual = log_f64_safe(log_inputs[i]);
        if (fabs(actual - log(log_inputs[i])) > 2e-13) {
            fprintf(stderr, "scalar log mismatch at %.3g\n", log_inputs[i]);
            return 1;
        }
    }

    static const double exp_inputs[] = {-700.0, -100.0, -1.0, -0.5, 0.0,
                                        0.5, 1.0, 100.0, 700.0};
    for (unsigned i = 0; i < sizeof(exp_inputs) / sizeof(exp_inputs[0]); ++i) {
        const double expected = exp(exp_inputs[i]);
        const double actual = exp_f64_safe(exp_inputs[i]);
        if (!isfinite(actual) || fabs(actual - expected) / expected > 3e-15) {
            fprintf(stderr, "scalar exp mismatch at %g\n", exp_inputs[i]);
            return 1;
        }
    }
    for (unsigned i = 0; i < 100000; ++i) {
        const double unit = (double)(next_u32() >> 8) / 16777215.0;
        const double x = (unit * 2.0 - 1.0) * 700.0;
        const double actual = exp_f64_safe(x);
        const double expected = exp(x);
        if (!isfinite(actual) || fabs(actual - expected) / expected > 4e-15) {
            fprintf(stderr, "scalar exp random mismatch at %.17g\n", x);
            return 1;
        }
    }

    double freq[64];
    init_rope_freqs_safe(freq, 128, 1000000.0f);
    for (unsigned i = 0; i < 64; ++i) {
        const double expected = pow(1000000.0, -(double)(2 * i) / 128.0);
        if (fabs(freq[i] - expected) > 2e-13) {
            fprintf(stderr, "scalar RoPE frequency mismatch at %u\n", i);
            return 1;
        }
    }

    const double factor = 4.0;
    const double theta = 1000000.0;
    const double orig = 4096.0;
    const double denom = 2.0 * log(theta);
    double low = floor(128.0 * log(orig / (2.0 * M_PI * 32.0)) / denom);
    if (low < 0.0) low = 0.0;
    double high = ceil(128.0 * log(orig / (2.0 * M_PI)) / denom);
    if (high > 127.0) high = 127.0;
    if (high == low) high += 0.001;
    yarn_adjust_safe(freq, 128, (float)theta, (float)factor, 4096);
    if (fabs(rope_mscale_safe - (0.1 * log(factor) + 1.0)) > 2e-15) {
        fputs("scalar YaRN attention scale mismatch\n", stderr);
        return 1;
    }
    for (unsigned i = 0; i < 64; ++i) {
        double ramp = ((double)i - low) / (high - low);
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        const double expected = pow(1000000.0, -(double)(2 * i) / 128.0) *
                                (1.0 + ramp * (1.0 / factor - 1.0));
        if (fabs(freq[i] - expected) > 3e-13) {
            fprintf(stderr, "scalar YaRN frequency mismatch at %u\n", i);
            return 1;
        }
    }
    float cosine[64], sine[64];
    compute_rope_cs_safe(cosine, sine, freq, 64, 12345);
    for (unsigned i = 0; i < 64; ++i) {
        const double angle = 12345.0 * freq[i];
        if (fabs((double)cosine[i] - cos(angle) * rope_mscale_safe) > 3e-7 ||
            fabs((double)sine[i] - sin(angle) * rope_mscale_safe) > 3e-7) {
            fprintf(stderr, "scalar RoPE table mismatch at %u\n", i);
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
    if (test_transcendentals_and_rope()) return 1;
    puts("safe scalar math: exp/sincos/log/RoPE/YaRN and vector primitives passed");
    return 0;
}
