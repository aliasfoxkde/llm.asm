/* Minimal compiled transcription of pinned GGML IQ4_NL dequantization. */
#include <stdint.h>

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
};

int ggml_iq4_nl_dequantize_fixture(const uint8_t *blocks, int64_t nblocks, float *out) {
    if (blocks == 0 || out == 0 || nblocks < 0) return 1;
    for (int64_t i = 0; i < nblocks; ++i) {
        const uint8_t *block = blocks + i * 18;
        const uint16_t scale_bits = (uint16_t) block[0] | ((uint16_t) block[1] << 8);
        union { uint16_t u; _Float16 f; } scale;
        scale.u = scale_bits;
        const float d = (float) scale.f;
        for (int64_t j = 0; j < 16; ++j) {
            const uint8_t q = block[2 + j];
            out[i * 32 + j] = d * kvalues_iq4nl[q & 0x0f];
            out[i * 32 + j + 16] = d * kvalues_iq4nl[q >> 4];
        }
    }
    return 0;
}
