#define _POSIX_C_SOURCE 200809L

#include "inkling_rcur_clip.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { TOKENS = 2, VALUES_PER_TOKEN = 24 * 16, VALUE_COUNT = TOKENS * VALUES_PER_TOKEN };

int main(void) {
    float projection[VALUE_COUNT];
    float scales[VALUES_PER_TOKEN];
    float guarded[VALUE_COUNT + 2];
    for (size_t i = 0; i < VALUE_COUNT; ++i)
        projection[i] = 0.125f;
    for (size_t i = 0; i < VALUES_PER_TOKEN; ++i)
        scales[i] = 1.0f;
    for (size_t i = 0; i < VALUE_COUNT + 2; ++i)
        guarded[i] = 19.0f;

    assert(inkling_rcur_clip_f32(projection, VALUE_COUNT, scales, VALUES_PER_TOKEN,
                                 TOKENS, 8.0f, guarded + 1, VALUE_COUNT) == 0);
    assert(guarded[0] == 19.0f && guarded[VALUE_COUNT + 1] == 19.0f);
    for (size_t i = 0; i < VALUE_COUNT; ++i)
        assert(guarded[i + 1] == projection[i]);

    float alias[VALUE_COUNT];
    memcpy(alias, projection, sizeof(alias));
    assert(inkling_rcur_clip_f32(alias, VALUE_COUNT, scales, VALUES_PER_TOKEN,
                                 TOKENS, 8.0f, alias, VALUE_COUNT) == 0);
    assert(memcmp(alias, projection, sizeof(alias)) == 0);

    for (size_t i = 0; i < VALUE_COUNT + 2; ++i)
        guarded[i] = 19.0f;
    assert(inkling_rcur_clip_f32(NULL, VALUE_COUNT, scales, VALUES_PER_TOKEN,
                                 TOKENS, 8.0f, guarded + 1, VALUE_COUNT) == 1);
    assert(inkling_rcur_clip_f32(projection, VALUE_COUNT, scales, VALUES_PER_TOKEN,
                                 0, 8.0f, guarded + 1, VALUE_COUNT) == 1);
    assert(inkling_rcur_clip_f32(projection, VALUE_COUNT, scales, VALUES_PER_TOKEN,
                                 TOKENS, NAN, guarded + 1, VALUE_COUNT) == 1);
    float non_finite[VALUE_COUNT];
    memcpy(non_finite, projection, sizeof(non_finite));
    non_finite[VALUES_PER_TOKEN] = INFINITY;
    assert(inkling_rcur_clip_f32(non_finite, VALUE_COUNT, scales, VALUES_PER_TOKEN,
                                 TOKENS, 8.0f, guarded + 1, VALUE_COUNT) == 1);
    assert(inkling_rcur_clip_f32(projection, VALUE_COUNT - 1, scales, VALUES_PER_TOKEN,
                                 TOKENS, 8.0f, guarded + 1, VALUE_COUNT) == 1);
    assert(inkling_rcur_clip_f32(projection, VALUE_COUNT, scales, VALUES_PER_TOKEN - 1,
                                 TOKENS, 8.0f, guarded + 1, VALUE_COUNT) == 1);
    for (size_t i = 0; i < VALUE_COUNT + 2; ++i)
        assert(guarded[i] == 19.0f);

    puts("PASS P1.363 Rcur clip parity contract, alias, guards and rejection cases");
    return 0;
}
