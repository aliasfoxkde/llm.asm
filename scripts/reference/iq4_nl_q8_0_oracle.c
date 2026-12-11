#include <math.h>
#include <stdint.h>

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
};

static float half_to_float(const uint8_t *p) {
    union { uint16_t bits; _Float16 value; } h;
    h.bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return (float)h.value;
}

int iq4_nl_q8_0_projection_oracle(const uint8_t *iq4, const uint8_t *q8,
                                  uint64_t nblocks, float *out) {
    if (!iq4 || !q8 || !nblocks || nblocks > UINT64_MAX / 34 || !out) return 1;
    float sumf = 0.0f;
    for (uint64_t b = 0; b < nblocks; ++b) {
        const uint8_t *w = iq4 + b * 18;
        const uint8_t *x = q8 + b * 34;
        const float d = half_to_float(x) * half_to_float(w);
        int32_t low_sum = 0, high_sum = 0;
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t packed = w[2 + j];
            low_sum += (int32_t)(int8_t)x[2 + j] * kvalues_iq4nl[packed & 15];
            high_sum += (int32_t)(int8_t)x[18 + j] * kvalues_iq4nl[packed >> 4];
        }
        sumf += d * (float)(low_sum + high_sum);
    }
    *out = sumf;
    return 0;
}

int iq4_nl_q8_0_projection_oracle_rows(const uint8_t *iq4_rows, uint64_t row_count,
                                       const uint8_t *q8, uint64_t nblocks,
                                       float *output) {
    if (!iq4_rows || !row_count || !q8 || !nblocks || !output ||
        nblocks > UINT64_MAX / 18 || row_count > UINT64_MAX / (nblocks * 18)) return 1;
    const uint64_t row_bytes = nblocks * 18;
    for (uint64_t row = 0; row < row_count; ++row)
        if (iq4_nl_q8_0_projection_oracle(iq4_rows + row * row_bytes, q8,
                                         nblocks, &output[row])) return 1;
    return 0;
}

int iq4_nl_quantize_q8_0_ref(const float *input, uint64_t nblocks, uint8_t *output) {
    if (!input || !output || !nblocks || nblocks > UINT64_MAX / 32 ||
        nblocks > UINT64_MAX / 34) return 1;
    for (uint64_t b = 0; b < nblocks; ++b) {
        const float *x = input + b * 32;
        uint8_t *y = output + b * 34;
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32; ++j) {
            const float a = fabsf(x[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        union { uint16_t bits; _Float16 value; } h;
        h.value = (_Float16)d;
        y[0] = (uint8_t)h.bits;
        y[1] = (uint8_t)(h.bits >> 8);
        for (uint32_t j = 0; j < 32; ++j) {
            long q = lroundf(x[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[2 + j] = (uint8_t)(int8_t)q;
        }
    }
    return 0;
}
