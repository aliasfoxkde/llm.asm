#include "inkling_iq3_xxs_q8_k_runtime.h"

#include "iq3_xxs_tables.h"

#include <limits.h>
#include <stddef.h>
#include <string.h>

static float fp16_to_float(uint16_t half) {
    const uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t mantissa = half & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int32_t unbiased = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --unbiased;
            }
            mantissa &= 0x03ffu;
            bits = sign | (uint32_t)(unbiased + 127) << 23 | mantissa << 13;
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | mantissa << 13;
    } else {
        bits = sign | (exponent + 112u) << 23 | mantissa << 13;
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int32_t dot_iq3_xxs_q8_k_block(const uint8_t *weight,
                                      const uint8_t *activation) {
    const uint8_t *qs = weight + 2;
    const uint8_t *scales = weight + 66;
    const int8_t *q8 = (const int8_t *)(activation + 4);
    int32_t block_sum = 0;
    for (uint32_t group = 0; group < 8; ++group) {
        const uint8_t *group_qs = qs + group * 8;
        uint32_t packed_scales;
        memcpy(&packed_scales, scales + group * 4, sizeof(packed_scales));
        const uint32_t scale = 2u * (packed_scales >> 28) + 1u;
        int32_t group_sum = 0;
        for (uint32_t lane = 0; lane < 4; ++lane) {
            const uint8_t signs = iq3xxs_signs[(packed_scales >> (7u * lane)) & 127u];
            const uint8_t *grid0 = iq3xxs_grid_u8 + group_qs[2u * lane] * 4u;
            const uint8_t *grid1 = iq3xxs_grid_u8 + group_qs[2u * lane + 1u] * 4u;
            const int8_t *input = q8 + group * 32u + lane * 8u;
            for (uint32_t j = 0; j < 4; ++j) {
                group_sum += (int32_t)grid0[j] * input[j] *
                             ((signs & iq3xxs_masks[j]) ? -1 : 1);
                group_sum += (int32_t)grid1[j] * input[j + 4] *
                             ((signs & iq3xxs_masks[j + 4]) ? -1 : 1);
            }
        }
        block_sum += group_sum * (int32_t)scale;
    }
    return block_sum;
}

int inkling_iq3_xxs_q8_k_row_dot(const void *iq3_row, const void *q8_blocks,
                                  uint64_t block_count, float *output) {
    if (!iq3_row || !q8_blocks || !output || block_count == 0 ||
        block_count > UINT32_MAX ||
        block_count > SIZE_MAX / INKLING_IQ3_XXS_BLOCK_BYTES ||
        block_count > SIZE_MAX / INKLING_Q8_K_BLOCK_BYTES) {
        return 1;
    }
    const uint8_t *weights = (const uint8_t *)iq3_row;
    const uint8_t *activations = (const uint8_t *)q8_blocks;
    float sum = 0.0f;
    for (uint64_t block = 0; block < block_count; ++block) {
        uint16_t half_bits;
        float activation_scale;
        memcpy(&half_bits, weights + block * INKLING_IQ3_XXS_BLOCK_BYTES,
               sizeof(half_bits));
        memcpy(&activation_scale,
               activations + block * INKLING_Q8_K_BLOCK_BYTES,
               sizeof(activation_scale));
        const float scale = fp16_to_float(half_bits) * activation_scale;
        const int32_t integer_sum = dot_iq3_xxs_q8_k_block(
            weights + block * INKLING_IQ3_XXS_BLOCK_BYTES,
            activations + block * INKLING_Q8_K_BLOCK_BYTES);
        sum += scale * (float)integer_sum;
    }
    *output = 0.25f * sum;
    return 0;
}

int inkling_iq3_xxs_project_range(const inkling_iq3_xxs_tensor_range *view,
                                   const void *q8_blocks,
                                   uint64_t q8_block_count, float *output) {
    if (!view || !view->row_payload || !q8_blocks || !output ||
        view->ggml_type_id != INKLING_GGML_TYPE_IQ3_XXS || view->rank != 2 ||
        !view->dimensions[0] || !view->dimensions[1] ||
        view->dimensions[0] % 256 != 0 || !view->row_count ||
        view->first_row >= view->dimensions[1] ||
        view->row_count > view->dimensions[1] - view->first_row) {
        return 1;
    }
    const uint64_t blocks_per_row = view->dimensions[0] / 256;
    if (!blocks_per_row || blocks_per_row > UINT32_MAX ||
        q8_block_count != blocks_per_row ||
        blocks_per_row > UINT64_MAX / INKLING_IQ3_XXS_BLOCK_BYTES) {
        return 1;
    }
    const uint64_t row_bytes = blocks_per_row * INKLING_IQ3_XXS_BLOCK_BYTES;
    if (view->dimensions[1] > UINT64_MAX / row_bytes ||
        view->tensor_byte_size != view->dimensions[1] * row_bytes ||
        view->row_count > UINT64_MAX / row_bytes ||
        view->payload_byte_size != view->row_count * row_bytes) {
        return 1;
    }
    const uint8_t *rows = (const uint8_t *)view->row_payload;
    for (uint64_t row = 0; row < view->row_count; ++row) {
        if (inkling_iq3_xxs_q8_k_row_dot(rows + row * row_bytes, q8_blocks,
                                         blocks_per_row, &output[row]) != 0) {
            return 1;
        }
    }
    return 0;
}

int inkling_iq3_xxs_project_indexed(
    const inkling_iq3_xxs_indexed_tensor *view, const void *q8_activations,
    uint64_t q8_payload_byte_size, uint64_t q8_block_count,
    uint64_t token_count, const int32_t *selected_ids, uint64_t top_k,
    float *output, uint64_t output_element_count) {
    if (!view || !view->weight_payload || !q8_activations || !selected_ids ||
        !output || view->ggml_type_id != INKLING_GGML_TYPE_IQ3_XXS ||
        view->rank != 3 || !view->dimensions[0] || !view->dimensions[1] ||
        !view->dimensions[2] || view->dimensions[0] % 256 != 0 ||
        token_count == 0 || top_k == 0 || top_k > view->dimensions[2]) {
        return 1;
    }

    const uint64_t blocks_per_row = view->dimensions[0] / 256;
    if (blocks_per_row > UINT64_MAX / INKLING_IQ3_XXS_BLOCK_BYTES ||
        q8_block_count != blocks_per_row) {
        return 1;
    }
    const uint64_t row_bytes = blocks_per_row * INKLING_IQ3_XXS_BLOCK_BYTES;
    if (view->dimensions[1] > UINT64_MAX / row_bytes) {
        return 1;
    }
    const uint64_t expert_bytes = view->dimensions[1] * row_bytes;
    if (view->dimensions[2] > UINT64_MAX / expert_bytes ||
        view->tensor_byte_size != view->dimensions[2] * expert_bytes ||
        view->payload_byte_size != view->tensor_byte_size ||
        token_count > UINT64_MAX / blocks_per_row ||
        token_count * blocks_per_row > UINT64_MAX / INKLING_Q8_K_BLOCK_BYTES ||
        q8_payload_byte_size !=
            token_count * blocks_per_row * INKLING_Q8_K_BLOCK_BYTES ||
        top_k > UINT64_MAX / token_count ||
        top_k * token_count > UINT64_MAX / view->dimensions[1] ||
        output_element_count != top_k * token_count * view->dimensions[1]) {
        return 1;
    }

    const uint8_t *weights = (const uint8_t *)view->weight_payload;
    const uint8_t *activations = (const uint8_t *)q8_activations;
    for (uint64_t route = 0; route < top_k; ++route) {
        for (uint64_t token = 0; token < token_count; ++token) {
            const int32_t expert = selected_ids[token * top_k + route];
            if (expert < 0 || (uint64_t)expert >= view->dimensions[2]) {
                return 1;
            }
            const uint8_t *expert_weights =
                weights + (uint64_t)expert * expert_bytes;
            const uint8_t *activation =
                activations + token * blocks_per_row * INKLING_Q8_K_BLOCK_BYTES;
            float *route_output =
                output + (token * top_k + route) * view->dimensions[1];
            for (uint64_t row = 0; row < view->dimensions[1]; ++row) {
                if (inkling_iq3_xxs_q8_k_row_dot(
                        expert_weights + row * row_bytes, activation,
                        blocks_per_row, &route_output[row]) != 0) {
                    return 1;
                }
            }
        }
    }
    return 0;
}
