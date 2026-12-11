#include "../shared/inkling_iq4_nl_dispatch.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern int iq4_nl_q8_0_projection_oracle(const uint8_t *, const uint8_t *, uint64_t, float *);
extern int iq4_nl_quantize_q8_0_ref(const float *, uint64_t, uint8_t *);

enum { EXPERTS = 3, SELECTIONS = 3, TOKENS = 2, INPUT_WIDTH = 64,
       OUTPUT_WIDTH = 5, BLOCKS = INPUT_WIDTH / 32, ROW_BYTES = BLOCKS * 18,
       EXPERT_BYTES = OUTPUT_WIDTH * ROW_BYTES, SLOT_COUNT = SELECTIONS * TOKENS };

typedef struct {
    const uint8_t *weights;
    uint64_t max_read_bytes;
    uint64_t read_count;
} range_context;

static int read_expert_rows(void *opaque, int32_t expert, uint64_t first,
                            uint64_t count, void *destination, uint64_t capacity) {
    range_context *ctx = opaque;
    const uint64_t bytes = count * ROW_BYTES;
    if (expert < 0 || expert >= EXPERTS || first + count > OUTPUT_WIDTH || capacity != bytes)
        return 1;
    const uint64_t offset = (uint64_t)expert * EXPERT_BYTES + first * ROW_BYTES;
    memcpy(destination, ctx->weights + offset, (size_t)bytes);
    if (bytes > ctx->max_read_bytes) ctx->max_read_bytes = bytes;
    ctx->read_count++;
    return 0;
}

static int verify(void) {
    const int32_t ids[SLOT_COUNT] = {2, 1, -1, 1, 2, 1};
    uint8_t weights[EXPERTS * EXPERT_BYTES];
    float activations[SLOT_COUNT * INPUT_WIDTH];
    float actual[SLOT_COUNT * OUTPUT_WIDTH];
    float expected[SLOT_COUNT * OUTPUT_WIDTH];
    uint8_t q8[BLOCKS * 34];
    memset(weights, 0, sizeof(weights));
    for (unsigned i = 0; i < sizeof(weights); i += ROW_BYTES) {
        for (unsigned b = 0; b < BLOCKS; ++b) {
            uint8_t *block = weights + i + b * 18;
            block[0] = 0x00; block[1] = 0x3c;
            for (unsigned j = 0; j < 16; ++j)
                block[2 + j] = (uint8_t)((j * 7u + i / ROW_BYTES + b) & 0xff);
        }
    }
    for (unsigned i = 0; i < SLOT_COUNT * INPUT_WIDTH; ++i)
        activations[i] = (float)((int)(i % 29) - 14) * 0.071f;
    memset(actual, 0xa5, sizeof(actual));

    uint64_t active = 0, inactive = 0;
    range_context reader = {weights, 0, 0};
    if (inkling_iq4_nl_dispatch_project_ranges(ids, EXPERTS, SELECTIONS, TOKENS,
            INPUT_WIDTH, OUTPUT_WIDTH, sizeof(weights), 2, read_expert_rows, &reader,
            activations, actual, &active, &inactive) || active != 5 || inactive != 1 ||
            reader.max_read_bytes > 2 * ROW_BYTES || reader.read_count != 6) return 0;

    memset(expected, 0, sizeof(expected));
    for (unsigned slot = 0; slot < SLOT_COUNT; ++slot) {
        if (ids[slot] == -1) continue;
        if (iq4_nl_quantize_q8_0_ref(activations + slot * INPUT_WIDTH, BLOCKS, q8)) return 0;
        const uint8_t *expert = weights + (unsigned)ids[slot] * EXPERT_BYTES;
        for (unsigned row = 0; row < OUTPUT_WIDTH; ++row)
            if (iq4_nl_q8_0_projection_oracle(expert + row * ROW_BYTES, q8, BLOCKS,
                    &expected[slot * OUTPUT_WIDTH + row])) return 0;
    }
    for (unsigned i = 0; i < SLOT_COUNT * OUTPUT_WIDTH; ++i)
        if (actual[i] != expected[i]) return 0;

    float unbounded[SLOT_COUNT * OUTPUT_WIDTH];
    if (inkling_iq4_nl_dispatch_project(ids, EXPERTS, SELECTIONS, TOKENS,
            INPUT_WIDTH, OUTPUT_WIDTH, weights, sizeof(weights), activations,
            unbounded, &active, &inactive) || active != 5 || inactive != 1) return 0;
    if (memcmp(actual, unbounded, sizeof(actual)) != 0) return 0;

    int32_t bad_ids[SLOT_COUNT];
    memcpy(bad_ids, ids, sizeof(ids)); bad_ids[0] = -2;
    for (unsigned i = 0; i < SLOT_COUNT * OUTPUT_WIDTH; ++i) actual[i] = 123.0f;
    if (!inkling_iq4_nl_dispatch_project(bad_ids, EXPERTS, SELECTIONS, TOKENS,
            INPUT_WIDTH, OUTPUT_WIDTH, weights, sizeof(weights), activations,
            actual, &active, &inactive)) return 0;
    for (unsigned i = 0; i < SLOT_COUNT * OUTPUT_WIDTH; ++i)
        if (actual[i] != 123.0f) return 0;
    if (!inkling_iq4_nl_dispatch_project(ids, EXPERTS, SELECTIONS, TOKENS,
            INPUT_WIDTH, OUTPUT_WIDTH, weights, sizeof(weights) - 1, activations,
            actual, &active, &inactive)) return 0;
    if (!inkling_iq4_nl_dispatch_project(ids, EXPERTS, SELECTIONS, TOKENS,
            31, OUTPUT_WIDTH, weights, sizeof(weights), activations,
            actual, &active, &inactive)) return 0;
    if (!inkling_iq4_nl_dispatch_project(ids, EXPERTS, SELECTIONS, TOKENS,
            UINT64_MAX - 31, OUTPUT_WIDTH, weights, sizeof(weights), activations,
            actual, &active, &inactive)) return 0;

    const int32_t inactive_ids[SLOT_COUNT] = {-1, -1, -1, -1, -1, -1};
    memset(actual, 0xa5, sizeof(actual));
    if (inkling_iq4_nl_dispatch_project(inactive_ids, EXPERTS, SELECTIONS, TOKENS,
            INPUT_WIDTH, OUTPUT_WIDTH, weights, sizeof(weights), activations,
            actual, &active, &inactive) || active != 0 || inactive != SLOT_COUNT) return 0;
    for (unsigned i = 0; i < SLOT_COUNT * OUTPUT_WIDTH; ++i)
        if (actual[i] != 0.0f) return 0;
    return 1;
}

int main(void) {
    if (!verify()) return 1;
    puts("P1.183 IQ4_NL indexed projection composition: PASS");
    return 0;
}
