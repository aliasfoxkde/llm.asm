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
enum backend { REPEATED_SINGLE, BATCH4 };

typedef struct {
    const uint16_t *matrix;
    const float *activations;
    float *outputs;
    inkling_bf16_tensor_range view;
} workload;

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

static uint64_t run_backend(workload *work, enum backend selected, uint64_t *cpu_elapsed) {
    const uint64_t cpu_start = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    const uint64_t start = clock_ns(CLOCK_MONOTONIC_RAW);
    volatile float sink = 0.0f;
    if (selected == BATCH4) {
        for (uint64_t token = 0; token < TOKENS; token += 4) {
            const float *input = work->activations + token * INPUT_WIDTH;
            float *output = work->outputs + token * ROWS;
            if (inkling_bf16_project_batch4_sse2(&work->view, input, INPUT_WIDTH, output) != 0)
                fail("four-token projection rejected benchmark inputs");
        }
    } else {
        for (uint64_t token = 0; token < TOKENS; ++token) {
            const float *input = work->activations + token * INPUT_WIDTH;
            float *output = work->outputs + token * ROWS;
            if (inkling_bf16_project_range(&work->view, input, INPUT_WIDTH, output) != 0)
                fail("single-token projection rejected benchmark inputs");
        }
    }
    for (uint64_t token = 0; token < TOKENS; ++token)
        sink += work->outputs[token * ROWS + token];
    const uint64_t elapsed = clock_ns(CLOCK_MONOTONIC_RAW) - start;
    *cpu_elapsed = clock_ns(CLOCK_PROCESS_CPUTIME_ID) - cpu_start;
    if (!isfinite(sink)) fail("benchmark output checksum is non-finite");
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
    workload work = {.matrix = matrix, .activations = activations,
                     .outputs = outputs, .view = view};

    if (inkling_bf16_project_batch4_sse2(&work.view, activations, INPUT_WIDTH, outputs) != 0)
        fail("batch preflight projection failed");
    if (inkling_bf16_project_batch4_sse2(&work.view,
                                         activations + 4 * INPUT_WIDTH, INPUT_WIDTH,
                                         outputs + 4 * ROWS) != 0)
        fail("second batch preflight projection failed");
    for (uint64_t token = 0; token < TOKENS; ++token) {
        const float *activation = activations + token * INPUT_WIDTH;
        const float *actual = outputs + token * ROWS;
        const float *upstream = expected + token * ROWS;
        if (bf16_f32_project_range_grouped_oracle(matrix, activation, INPUT_WIDTH, ROWS,
                                                  reference) != 0)
            fail("grouped C oracle failed");
        for (uint64_t row = 0; row < ROWS; ++row) {
            if (!isfinite(actual[row]) || actual[row] != reference[row] ||
                fabsf(actual[row] - upstream[row]) > 2e-4f) {
                fprintf(stderr, "batch preflight mismatch token=%llu row=%llu actual=%.9g ref=%.9g upstream=%.9g\n",
                        (unsigned long long)token, (unsigned long long)row, actual[row],
                        reference[row], upstream[row]);
                fail("batch preflight parity failed");
            }
        }
    }

    for (uint32_t i = 0; i < warmups; ++i) {
        uint64_t ignored;
        (void)run_backend(&work, REPEATED_SINGLE, &ignored);
        (void)run_backend(&work, BATCH4, &ignored);
    }
    puts("sample\torder\trepeated_single_ns\trepeated_single_cpu_ns\tbatch4_ns\tbatch4_cpu_ns");
    for (uint32_t sample = 0; sample < samples; ++sample) {
        uint64_t wall[2];
        uint64_t cpu[2];
        const enum backend first = sample % 2 == 0 ? REPEATED_SINGLE : BATCH4;
        const enum backend second = first == REPEATED_SINGLE ? BATCH4 : REPEATED_SINGLE;
        wall[first] = run_backend(&work, first, &cpu[first]);
        wall[second] = run_backend(&work, second, &cpu[second]);
        printf("%u\t%s-%s\t%llu\t%llu\t%llu\t%llu\n", sample,
               first == REPEATED_SINGLE ? "single" : "batch4",
               second == BATCH4 ? "batch4" : "single",
               (unsigned long long)wall[REPEATED_SINGLE],
               (unsigned long long)cpu[REPEATED_SINGLE],
               (unsigned long long)wall[BATCH4],
               (unsigned long long)cpu[BATCH4]);
    }
    free(reference);
    free(outputs);
    free(expected);
    free(activations);
    free(matrix);
    return 0;
}
