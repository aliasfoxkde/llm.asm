/* Ordered scalar Q6_K x Q8_K projection oracle, based on pinned GGML layouts. */
#include <stdint.h>

int q6_k_q8_k_projection_oracle(const uint8_t *q6, const uint8_t *q8,
                                uint64_t nblocks, float *output) {
    if (!q6 || !q8 || !nblocks || !output) return 1;
    float sum = 0.0f;
    for (uint64_t block_index = 0; block_index < nblocks; ++block_index) {
        const uint8_t *weight = q6 + block_index * 210;
        const uint8_t *activation = q8 + block_index * 292;
        union { uint16_t bits; _Float16 value; } half;
        half.bits = (uint16_t)weight[208] | ((uint16_t)weight[209] << 8);
        const float d6 = (float)half.value;
        float d8;
        __builtin_memcpy(&d8, activation, sizeof(d8));
        for (uint32_t i = 0; i < 256; ++i) {
            const uint32_t half_index = i >> 7;
            const uint32_t within = i & 127;
            const uint32_t group = within >> 5;
            const uint32_t lane = within & 31;
            const uint32_t ql_index = half_index * 64 + (group & 1) * 32 + lane;
            const uint8_t packed = weight[ql_index];
            const uint32_t nibble = group < 2 ? packed & 15 : packed >> 4;
            const uint32_t qh_index = half_index * 32 + lane;
            const uint32_t high = (weight[128 + qh_index] >> (group * 2)) & 3;
            const int32_t code = (int32_t)(nibble | (high << 4)) - 32;
            const uint32_t scale_index = half_index * 8 + group * 2 + lane / 16;
            const int8_t scale = (int8_t)weight[192 + scale_index];
            const float decoded = (d6 * (float)scale) * (float)code;
            const int8_t activation_code = (int8_t)activation[4 + i];
            const float decoded_activation = d8 * (float)activation_code;
            sum += decoded * decoded_activation;
        }
    }
    *output = sum;
    return 0;
}
