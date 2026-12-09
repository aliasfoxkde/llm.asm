/* Independent scalar IQ4_XS x Q8_K projection reference for deterministic tests. */
#include <stdint.h>
#include <string.h>

static const int8_t values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
};

int iq4_xs_q8_k_projection_reference(const uint8_t *iq4, const uint8_t *q8,
                                     uint64_t blocks, double *output) {
    if (!iq4 || !q8 || !blocks || !output) return 1;
    double total = 0.0;
    for (uint64_t block = 0; block < blocks; ++block) {
        const uint8_t *w = iq4 + block * 136;
        const uint8_t *x = q8 + block * 292;
        const uint16_t half_bits = (uint16_t)w[0] | ((uint16_t)w[1] << 8);
        union { uint16_t bits; _Float16 value; } half = {half_bits};
        const double weight_scale = (double)half.value;
        const uint16_t high_scales = (uint16_t)w[2] | ((uint16_t)w[3] << 8);
        float activation_scale_f32 = 0.0f;
        memcpy(&activation_scale_f32, x, sizeof(activation_scale_f32));
        for (uint32_t group = 0; group < 8; ++group) {
            const uint8_t packed_scale = w[4 + group / 2];
            const uint32_t low = (packed_scale >> (4 * (group & 1))) & 15;
            const uint32_t high = (high_scales >> (2 * group)) & 3;
            const int scale_index = (int)(low | (high << 4)) - 32;
            const double scale = weight_scale * (double)scale_index;
            const uint8_t *nibbles = w + 8 + group * 16;
            const int8_t *codes = (const int8_t *)(x + 4 + group * 32);
            int32_t dot = 0;
            for (uint32_t lane = 0; lane < 16; ++lane) {
                dot += (int32_t)values[nibbles[lane] & 15] * (int32_t)codes[lane];
                dot += (int32_t)values[nibbles[lane] >> 4] * (int32_t)codes[lane + 16];
            }
            total += scale * (double)activation_scale_f32 * (double)dot;
        }
    }
    *output = total;
    return 0;
}
