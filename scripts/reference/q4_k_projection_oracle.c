#include <stdint.h>

static float half_to_float(const uint8_t *p) {
    union { uint16_t bits; _Float16 value; } h;
    h.bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return (float)h.value;
}

static void scale_min(const uint8_t *scales, unsigned j, unsigned *d, unsigned *m) {
    if (j < 4) {
        *d = scales[j] & 63;
        *m = scales[j + 4] & 63;
    } else {
        *d = (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4);
        *m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

int q4_k_q8_k_projection_oracle(const uint8_t *q4, const uint8_t *q8,
                                uint64_t nblocks, float *out) {
    if (!q4 || !q8 || !nblocks || !out) return 1;
    float sum = 0.0f;
    for (uint64_t b = 0; b < nblocks; ++b) {
        const uint8_t *w = q4 + b * 144;
        const uint8_t *x = q8 + b * 292;
        const float d = half_to_float(w);
        const float dmin = half_to_float(w + 2);
        float dx;
        __builtin_memcpy(&dx, x, sizeof(dx));
        for (unsigned i = 0; i < 256; ++i) {
            const unsigned group = i >> 6;
            const unsigned lane = i & 63;
            const unsigned j = group * 2 + (lane >> 5);
            const unsigned qlane = lane & 31;
            unsigned scale, minimum;
            scale_min(w + 4, j, &scale, &minimum);
            const uint8_t packed = w[16 + group * 32 + qlane];
            const unsigned quant = lane < 32 ? packed & 15 : packed >> 4;
            const float weight = (d * (float)scale) * (float)quant - dmin * (float)minimum;
            const int8_t xq = (int8_t)x[4 + i];
            const float activation = dx * (float)xq;
            sum += weight * activation;
        }
    }
    *out = sum;
    return 0;
}
