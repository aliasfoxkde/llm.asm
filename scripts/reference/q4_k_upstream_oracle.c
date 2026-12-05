/* Minimal compiled transcription of pinned GGML Q4_K dequantization. */
#include <stdint.h>

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

int ggml_q4_k_dequantize_fixture(const uint8_t *blocks, int64_t nblocks, float *out) {
    if (blocks == 0 || out == 0 || nblocks < 0) return 1;
    for (int64_t ib = 0; ib < nblocks; ++ib) {
        const uint8_t *block = blocks + ib * 144;
        const uint16_t d_bits = (uint16_t) block[0] | ((uint16_t) block[1] << 8);
        const uint16_t min_bits = (uint16_t) block[2] | ((uint16_t) block[3] << 8);
        union { uint16_t u; _Float16 f; } dh, mh;
        dh.u = d_bits;
        mh.u = min_bits;
        const float d = (float) dh.f;
        const float min = (float) mh.f;
        const uint8_t *scales = block + 4;
        const uint8_t *q = block + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is, scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) out[ib * 256 + j + l] = d1 * (q[l] & 0x0f) - m1;
            for (int l = 0; l < 32; ++l) out[ib * 256 + j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
    return 0;
}
