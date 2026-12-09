#define _POSIX_C_SOURCE 200809L
#include "inkling_bf16_runtime.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern int bf16_f32_project_range_grouped_oracle(const uint16_t *matrix,
                                                  const float *activation,
                                                  uint64_t input_width, uint64_t row_count,
                                                  float *output);

enum { INPUT_WIDTH = 2304, ROWS = 384, TOKENS = 8 };
enum backend { TWO_BATCH4, BATCH8 };

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(2);
}

static void read_exact(const char *path, void *data, size_t bytes) {
    FILE *file = fopen(path, "rb");
    if (!file) fail("cannot open benchmark input");
    if (fread(data, 1, bytes, file) != bytes || fgetc(file) != EOF)
        fail("benchmark input size differs");
    fclose(file);
}

static uint64_t clock_ns(clockid_t id) {
    struct timespec time;
    if (clock_gettime(id, &time) != 0) fail("clock_gettime failed");
    return (uint64_t)time.tv_sec * UINT64_C(1000000000) + (uint64_t)time.tv_nsec;
}

static uint64_t run_backend(const inkling_bf16_tensor_range *view,
                            const float *activations, float *outputs,
                            enum backend selected, uint64_t *cpu_elapsed) {
    const uint64_t cpu_start = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    const uint64_t start = clock_ns(CLOCK_MONOTONIC_RAW);
    if (selected == BATCH8) {
        if (inkling_bf16_project_batch8_sse2(view, activations, INPUT_WIDTH, outputs) != 0)
            fail("eight-token projection rejected benchmark inputs");
    } else {
        for (uint64_t token = 0; token < TOKENS; token += 4) {
            if (inkling_bf16_project_batch4_sse2(
                    view, activations + token * INPUT_WIDTH, INPUT_WIDTH,
                    outputs + token * ROWS) != 0)
                fail("four-token projection rejected benchmark inputs");
        }
    }
    volatile float sink = 0.0f;
    for (uint64_t token = 0; token < TOKENS; ++token)
        sink += outputs[token * ROWS + token];
    const uint64_t elapsed = clock_ns(CLOCK_MONOTONIC_RAW) - start;
    *cpu_elapsed = clock_ns(CLOCK_PROCESS_CPUTIME_ID) - cpu_start;
    if (!isfinite(sink)) fail("benchmark checksum is non-finite");
    return elapsed;
}

int main(int argc, char **argv) {
    if (argc != 6) fail("usage: bench WEIGHT ACTIVATIONS EXPECTED WARMUPS SAMPLES");
    const uint32_t warmups = (uint32_t)strtoul(argv[4], NULL, 10);
    const uint32_t samples = (uint32_t)strtoul(argv[5], NULL, 10);
    if (!warmups || samples < 3) fail("benchmark requires warmups and at least three samples");

    const size_t matrix_bytes = (size_t)INPUT_WIDTH * ROWS * sizeof(uint16_t);
    uint16_t *matrix = (uint16_t *)malloc(matrix_bytes);
    float *activations = (float *)malloc((size_t)TOKENS * INPUT_WIDTH * sizeof(float));
    float *expected = (float *)malloc((size_t)TOKENS * ROWS * sizeof(float));
    float *outputs = (float *)malloc((size_t)TOKENS * ROWS * sizeof(float));
    float *reference = (float *)malloc((size_t)ROWS * sizeof(float));
    if (!matrix || !activations || !expected || !outputs || !reference)
        fail("allocation failed");
    read_exact(argv[1], matrix, matrix_bytes);
    read_exact(argv[2], activations, (size_t)TOKENS * INPUT_WIDTH * sizeof(float));
    read_exact(argv[3], expected, (size_t)TOKENS * ROWS * sizeof(float));

    inkling_bf16_tensor_range view = {
        .ggml_type_id = INKLING_GGML_TYPE_BF16,
        .rank = 2,
        .dimensions = {INPUT_WIDTH, ROWS},
        .tensor_byte_size = matrix_bytes,
        .first_row = 0,
        .row_count = ROWS,
        .payload_byte_size = matrix_bytes,
        .row_payload = matrix,
    };
    if (inkling_bf16_project_batch8_sse2(&view, activations, INPUT_WIDTH, outputs) != 0)
        fail("eight-token preflight failed");
    for (uint64_t token = 0; token < TOKENS; ++token) {
        const float *activation = activations + token * INPUT_WIDTH;
        const float *actual = outputs + token * ROWS;
        const float *upstream = expected + token * ROWS;
        if (bf16_f32_project_range_grouped_oracle(matrix, activation, INPUT_WIDTH, ROWS,
                                                  reference) != 0)
            fail("grouped C oracle failed");
        for (uint64_t row = 0; row < ROWS; ++row) {
            if (!isfinite(actual[row]) || actual[row] != reference[row] ||
                fabsf(actual[row] - upstream[row]) > 2e-4f)
                fail("eight-token preflight parity failed");
        }
    }

    for (uint32_t i = 0; i < warmups; ++i) {
        uint64_t ignored;
        (void)run_backend(&view, activations, outputs, TWO_BATCH4, &ignored);
        (void)run_backend(&view, activations, outputs, BATCH8, &ignored);
    }
    puts("sample\torder\ttwo_batch4_ns\ttwo_batch4_cpu_ns\tbatch8_ns\tbatch8_cpu_ns");
    for (uint32_t sample = 0; sample < samples; ++sample) {
        uint64_t wall[2], cpu[2];
        const enum backend first = sample % 2 == 0 ? TWO_BATCH4 : BATCH8;
        const enum backend second = first == TWO_BATCH4 ? BATCH8 : TWO_BATCH4;
        wall[first] = run_backend(&view, activations, outputs, first, &cpu[first]);
        wall[second] = run_backend(&view, activations, outputs, second, &cpu[second]);
        printf("%u\t%s-%s\t%llu\t%llu\t%llu\t%llu\n", sample,
               first == TWO_BATCH4 ? "two_batch4" : "batch8",
               second == BATCH8 ? "batch8" : "two_batch4",
               (unsigned long long)wall[TWO_BATCH4],
               (unsigned long long)cpu[TWO_BATCH4],
               (unsigned long long)wall[BATCH8],
               (unsigned long long)cpu[BATCH8]);
    }

    free(reference);
    free(outputs);
    free(expected);
    free(activations);
    free(matrix);
    return 0;
}
