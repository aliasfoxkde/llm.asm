#define _POSIX_C_SOURCE 200809L
#include "inkling_bf16_runtime.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern int bf16_f32_project_range_oracle(const uint16_t *matrix, const float *activation,
                                         uint64_t input_width, uint64_t row_count,
                                         float *output);

enum { INPUT_WIDTH = 2304, ROWS = 384, TOKENS = 8 };

typedef struct {
    const uint16_t *matrix;
    const float *activations;
    float *output;
    inkling_bf16_tensor_range view;
} workload;

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(2);
}

static void read_exact(const char *path, void *data, size_t bytes) {
    FILE *file = fopen(path, "rb");
    if (!file) fail("cannot open benchmark input");
    if (fread(data, 1, bytes, file) != bytes || fgetc(file) != EOF) fail("benchmark input size differs");
    fclose(file);
}

static uint64_t now_ns(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &time) != 0) fail("clock_gettime failed");
    return (uint64_t)time.tv_sec * UINT64_C(1000000000) + (uint64_t)time.tv_nsec;
}

static uint64_t process_ns(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time) != 0) fail("process clock_gettime failed");
    return (uint64_t)time.tv_sec * UINT64_C(1000000000) + (uint64_t)time.tv_nsec;
}

static uint64_t run_backend(workload *work, int use_assembly, uint64_t *cpu_elapsed) {
    uint64_t cpu_start = process_ns();
    uint64_t start = now_ns();
    volatile float sink = 0.0f;
    for (uint64_t token = 0; token < TOKENS; ++token) {
        const float *activation = work->activations + token * INPUT_WIDTH;
        int status = use_assembly
            ? inkling_bf16_project_range_scalar(&work->view, activation, INPUT_WIDTH,
                                                work->output)
            : bf16_f32_project_range_oracle(work->matrix, activation, INPUT_WIDTH, ROWS, work->output);
        if (status != 0) fail("projection rejected fixed benchmark inputs");
        sink += work->output[token % ROWS];
    }
    uint64_t elapsed = now_ns() - start;
    *cpu_elapsed = process_ns() - cpu_start;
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
    float *output = (float *)malloc((size_t)ROWS * sizeof(float));
    float *assembly = (float *)malloc((size_t)ROWS * sizeof(float));
    if (!matrix || !activations || !expected || !output || !assembly) fail("allocation failed");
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
    workload work = {.matrix = matrix, .activations = activations, .output = output, .view = view};

    for (uint64_t token = 0; token < TOKENS; ++token) {
        const float *activation = activations + token * INPUT_WIDTH;
        float *reference = expected + token * ROWS;
        if (inkling_bf16_project_range_scalar(&work.view, activation, INPUT_WIDTH, assembly) != 0 ||
            bf16_f32_project_range_oracle(matrix, activation, INPUT_WIDTH, ROWS, output) != 0)
            fail("preflight projection failed");
        for (uint64_t row = 0; row < ROWS; ++row) {
            if (assembly[row] != output[row] || !isfinite(assembly[row]) ||
                fabsf(assembly[row] - reference[row]) > 2e-4f)
                fail("benchmark preflight parity failed");
        }
    }

    for (uint32_t i = 0; i < warmups; ++i) {
        uint64_t unused_cpu;
        (void)run_backend(&work, 1, &unused_cpu);
        (void)run_backend(&work, 0, &unused_cpu);
    }
    puts("sample\torder\tassembly_ns\tassembly_cpu_ns\tc_oracle_ns\tc_oracle_cpu_ns");
    for (uint32_t sample = 0; sample < samples; ++sample) {
        uint64_t assembly_ns;
        uint64_t assembly_cpu_ns;
        uint64_t oracle_ns;
        uint64_t oracle_cpu_ns;
        if (sample % 2 == 0) {
            assembly_ns = run_backend(&work, 1, &assembly_cpu_ns);
            oracle_ns = run_backend(&work, 0, &oracle_cpu_ns);
        } else {
            oracle_ns = run_backend(&work, 0, &oracle_cpu_ns);
            assembly_ns = run_backend(&work, 1, &assembly_cpu_ns);
        }
        printf("%u\t%s\t%llu\t%llu\t%llu\t%llu\n", sample,
               sample % 2 == 0 ? "assembly-first" : "c-first",
               (unsigned long long)assembly_ns, (unsigned long long)assembly_cpu_ns,
               (unsigned long long)oracle_ns, (unsigned long long)oracle_cpu_ns);
    }
    free(assembly);
    free(output);
    free(expected);
    free(activations);
    free(matrix);
    return 0;
}
