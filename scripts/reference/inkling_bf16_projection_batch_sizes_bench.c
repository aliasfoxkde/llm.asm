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

enum { INPUT_WIDTH = 2304, ROWS = 384, MAX_TOKENS = 17 };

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

static uint64_t run_repeated(const inkling_bf16_tensor_range *view,
                             const float *activations, uint32_t tokens,
                             float *outputs, uint64_t *cpu_elapsed) {
    const uint64_t cpu_start = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    const uint64_t start = clock_ns(CLOCK_MONOTONIC_RAW);
    for (uint32_t token = 0; token < tokens; ++token) {
        if (inkling_bf16_project_range(view, activations + (size_t)token * INPUT_WIDTH,
                                       INPUT_WIDTH, outputs + (size_t)token * ROWS) != 0)
            fail("single-token projection rejected benchmark inputs");
    }
    volatile float sink = 0.0f;
    for (uint32_t token = 0; token < tokens; ++token)
        sink += outputs[(size_t)token * ROWS + token];
    const uint64_t elapsed = clock_ns(CLOCK_MONOTONIC_RAW) - start;
    *cpu_elapsed = clock_ns(CLOCK_PROCESS_CPUTIME_ID) - cpu_start;
    if (!isfinite(sink)) fail("single-token checksum is non-finite");
    return elapsed;
}

static uint64_t run_variable(const inkling_bf16_tensor_range *view,
                             const float *activations, uint32_t tokens,
                             float *outputs, uint64_t *cpu_elapsed) {
    const uint64_t cpu_start = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    const uint64_t start = clock_ns(CLOCK_MONOTONIC_RAW);
    if (inkling_bf16_project_batch_sse2(view, activations, INPUT_WIDTH, tokens, outputs) != 0)
        fail("variable-token projection rejected benchmark inputs");
    volatile float sink = 0.0f;
    for (uint32_t token = 0; token < tokens; ++token)
        sink += outputs[(size_t)token * ROWS + token];
    const uint64_t elapsed = clock_ns(CLOCK_MONOTONIC_RAW) - start;
    *cpu_elapsed = clock_ns(CLOCK_PROCESS_CPUTIME_ID) - cpu_start;
    if (!isfinite(sink)) fail("variable-token checksum is non-finite");
    return elapsed;
}

int main(int argc, char **argv) {
    if (argc != 6) fail("usage: bench WEIGHT ACTIVATIONS EXPECTED WARMUPS SAMPLES");
    const uint32_t warmups = (uint32_t)strtoul(argv[4], NULL, 10);
    const uint32_t samples = (uint32_t)strtoul(argv[5], NULL, 10);
    if (!warmups || samples < 3) fail("benchmark requires warmups and at least three samples");

    const size_t matrix_bytes = (size_t)INPUT_WIDTH * ROWS * sizeof(uint16_t);
    uint16_t *matrix = (uint16_t *)malloc(matrix_bytes);
    float *activations = (float *)malloc((size_t)MAX_TOKENS * INPUT_WIDTH * sizeof(float));
    float *expected = (float *)malloc((size_t)MAX_TOKENS * ROWS * sizeof(float));
    float *outputs = (float *)malloc((size_t)MAX_TOKENS * ROWS * sizeof(float));
    float *reference = (float *)malloc((size_t)ROWS * sizeof(float));
    if (!matrix || !activations || !expected || !outputs || !reference)
        fail("allocation failed");
    read_exact(argv[1], matrix, matrix_bytes);
    read_exact(argv[2], activations, (size_t)MAX_TOKENS * INPUT_WIDTH * sizeof(float));
    read_exact(argv[3], expected, (size_t)MAX_TOKENS * ROWS * sizeof(float));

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

    if (inkling_bf16_project_batch_sse2(&view, activations, INPUT_WIDTH,
                                        MAX_TOKENS, outputs) != 0)
        fail("variable-batch preflight failed");
    for (uint32_t token = 0; token < MAX_TOKENS; ++token) {
        const float *activation = activations + (size_t)token * INPUT_WIDTH;
        const float *actual = outputs + (size_t)token * ROWS;
        const float *upstream = expected + (size_t)token * ROWS;
        if (bf16_f32_project_range_grouped_oracle(matrix, activation, INPUT_WIDTH, ROWS,
                                                  reference) != 0)
            fail("grouped C oracle failed");
        for (uint32_t row = 0; row < ROWS; ++row) {
            if (!isfinite(actual[row]) || actual[row] != reference[row] ||
                fabsf(actual[row] - upstream[row]) > 2e-4f)
                fail("variable-batch preflight parity failed");
        }
    }

    puts("tokens\tsample\torder\trepeated_single_ns\trepeated_single_cpu_ns\tvariable_batch_ns\tvariable_batch_cpu_ns");
    for (uint32_t tokens = 1; tokens <= MAX_TOKENS; ++tokens) {
        for (uint32_t i = 0; i < warmups; ++i) {
            uint64_t ignored;
            (void)run_repeated(&view, activations, tokens, outputs, &ignored);
            (void)run_variable(&view, activations, tokens, outputs, &ignored);
        }
        for (uint32_t sample = 0; sample < samples; ++sample) {
            uint64_t repeated_ns, repeated_cpu_ns, variable_ns, variable_cpu_ns;
            if ((sample + tokens) % 2 == 0) {
                repeated_ns = run_repeated(&view, activations, tokens, outputs,
                                           &repeated_cpu_ns);
                variable_ns = run_variable(&view, activations, tokens, outputs,
                                           &variable_cpu_ns);
            } else {
                variable_ns = run_variable(&view, activations, tokens, outputs,
                                           &variable_cpu_ns);
                repeated_ns = run_repeated(&view, activations, tokens, outputs,
                                           &repeated_cpu_ns);
            }
            printf("%u\t%u\t%u\t%llu\t%llu\t%llu\t%llu\n", tokens, sample,
                   (sample + tokens) % 2,
                   (unsigned long long)repeated_ns,
                   (unsigned long long)repeated_cpu_ns,
                   (unsigned long long)variable_ns,
                   (unsigned long long)variable_cpu_ns);
        }
    }

    free(reference);
    free(outputs);
    free(expected);
    free(activations);
    free(matrix);
    return 0;
}
