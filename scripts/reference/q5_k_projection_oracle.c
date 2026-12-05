/* Independent scalar Q5_K row projection oracle for bounded fixtures. */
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

static void decode_block(const uint8_t *block, float *out) {
    const uint16_t d_bits = (uint16_t) block[0] | ((uint16_t) block[1] << 8);
    const uint16_t min_bits = (uint16_t) block[2] | ((uint16_t) block[3] << 8);
    union { uint16_t u; _Float16 f; } dh, mh;
    dh.u = d_bits;
    mh.u = min_bits;
    const float d = (float) dh.f;
    const float min = (float) mh.f;
    const uint8_t *scales = block + 4;
    const uint8_t *qh = block + 16;
    const uint8_t *ql = block + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is, scales, &sc, &m);
        const float d1 = d * sc;
        const float m1 = min * m;
        get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc;
        const float m2 = min * m;
        for (int l = 0; l < 32; ++l) out[j + l] = d1 * ((ql[l] & 0x0f) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

int q5_k_row_projection(const uint8_t *blocks, int64_t nblocks,
                        const float *activation, float *projection) {
    if (blocks == 0 || activation == 0 || projection == 0 || nblocks <= 0) return 1;
    float sum = 0.0f;
    float values[256];
    for (int64_t ib = 0; ib < nblocks; ++ib) {
        decode_block(blocks + ib * 176, values);
        for (int i = 0; i < 256; ++i) {
            sum = sum + values[i] * activation[ib * 256 + i];
        }
    }
    *projection = sum;
    return 0;
}

int q5_k_matvec_rows(const uint8_t *blocks, int64_t nrows, int64_t blocks_per_row,
                     const float *activation, float *projections) {
    if (blocks == 0 || activation == 0 || projections == 0 || nrows <= 0 || blocks_per_row <= 0) return 1;
    const int64_t row_bytes = blocks_per_row * 176;
    for (int64_t row = 0; row < nrows; ++row) {
        if (q5_k_row_projection(blocks + row * row_bytes, blocks_per_row,
                                activation, &projections[row]) != 0) return 1;
    }
    return 0;
}
