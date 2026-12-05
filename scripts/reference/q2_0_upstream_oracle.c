/* Formula transcription of pinned ggml dequantize_row_q2_0. */
#include <stdint.h>
#include <string.h>

int ggml_q2_0_dequantize_fixture(const uint8_t *src, int64_t blocks,
                                 int64_t group, float *dst) {
    if (!src || !dst || blocks < 0 || (group != 64 && group != 128)) return -1;
    for (int64_t b = 0; b < blocks; ++b) {
        uint16_t bits;
        memcpy(&bits, src + b * (2 + group / 4), sizeof(bits));
        uint16_t sign = bits & 0x8000u;
        uint16_t exp = bits & 0x7c00u;
        uint16_t mant = bits & 0x03ffu;
        float d;
        if (exp == 0x7c00u) {
            uint32_t fbits = ((uint32_t)sign << 16) | 0x7f800000u | ((uint32_t)mant << 13);
            memcpy(&d, &fbits, sizeof(d));
        } else if (exp == 0) {
            if (mant == 0) d = sign ? -0.0f : 0.0f;
            else d = (sign ? -1.0f : 1.0f) * (float)mant * 0x1p-24f;
        } else {
            uint32_t fbits = ((uint32_t)sign << 16) |
                             ((uint32_t)(((exp >> 10) + 112u) & 0xffu) << 23) |
                             ((uint32_t)mant << 13);
            memcpy(&d, &fbits, sizeof(d));
        }
        for (int64_t j = 0; j < group; ++j) {
            uint8_t q = (src[b * (2 + group / 4) + 2 + j / 4] >> ((j % 4) * 2)) & 3;
            dst[b * group + j] = ((int)q - 1) * d;
        }
    }
    return 0;
}
