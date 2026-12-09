#include <stdint.h>

static float round_f32_to_bf16(float value) {
    union { float f; uint32_t u; } bits = {.f = value};
    const uint32_t lsb = (bits.u >> 16) & 1u;
    bits.u += 0x7fffu + lsb;
    bits.u &= 0xffff0000u;
    return bits.f;
}

int bf16_f32_project_range_oracle(const uint16_t *matrix, const float *activation,
                                  uint64_t input_width, uint64_t row_count,
                                  float *output) {
    if (!matrix || !activation || !output || !input_width || !row_count ||
        input_width > UINT64_MAX / sizeof(uint16_t) ||
        row_count > UINT64_MAX / (input_width * sizeof(uint16_t)))
        return 1;
    for (uint64_t row = 0; row < row_count; ++row) {
        float sum = 0.0f;
        const uint16_t *weights = matrix + row * input_width;
        for (uint64_t column = 0; column < input_width; ++column) {
            union { float f; uint32_t u; } weight = {.u = (uint32_t)weights[column] << 16};
            const float input_bf16 = round_f32_to_bf16(activation[column]);
            sum = sum + weight.f * input_bf16;
        }
        output[row] = sum;
    }
    return 0;
}

int bf16_f32_project_range_grouped_oracle(const uint16_t *matrix, const float *activation,
                                          uint64_t input_width, uint64_t row_count,
                                          float *output) {
    if (!matrix || !activation || !output || !input_width || !row_count ||
        input_width > UINT32_MAX || row_count > UINT64_MAX / (input_width * sizeof(uint16_t)))
        return 1;
    for (uint64_t row = 0; row < row_count; ++row) {
        float lanes[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint16_t *weights = matrix + row * input_width;
        for (uint64_t column = 0; column < input_width; ++column) {
            union { float f; uint32_t u; } weight = {.u = (uint32_t)weights[column] << 16};
            const float input_bf16 = round_f32_to_bf16(activation[column]);
            const uint32_t lane = (uint32_t)column & 3u;
            lanes[lane] = lanes[lane] + weight.f * input_bf16;
        }
        const float even_lanes = lanes[0] + lanes[2];
        const float odd_lanes = lanes[1] + lanes[3];
        output[row] = even_lanes + odd_lanes;
    }
    return 0;
}
