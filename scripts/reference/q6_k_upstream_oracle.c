/* Minimal compiled transcription of pinned GGML Q6_K dequantization. */
#include <stdint.h>

int ggml_q6_k_dequantize_fixture(const uint8_t *blocks, int64_t nblocks, float *out) {
    if (blocks == 0 || out == 0 || nblocks < 0) return 1;
    for (int64_t ib = 0; ib < nblocks; ++ib) {
        const uint8_t *block = blocks + ib * 210;
        const uint8_t *ql = block;
        const uint8_t *qh = block + 128;
        const int8_t *sc = (const int8_t *) (block + 192);
        const uint16_t d_bits = (uint16_t) block[208] | ((uint16_t) block[209] << 8);
        union { uint16_t u; _Float16 f; } dh;
        dh.u = d_bits;
        const float d = (float) dh.f;
        float *y = out + ib * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t) ((ql[l + 0] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t) ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return 0;
}
