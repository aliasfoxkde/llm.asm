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
extern int bf16_f32_project_range_grouped_oracle(const uint16_t *matrix,
                                                  const float *activation,
                                                  uint64_t input_width, uint64_t row_count,
                                                  float *output);

enum { INPUT_WIDTH = 2304, ROWS = 384, TOKENS = 8 };
enum backend { SCALAR_ASM, SSE2_ASM, C_ORACLE };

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

static uint64_t clock_ns(clockid_t id) {
    struct timespec time;
    if (clock_gettime(id, &time) != 0) fail("clock_gettime failed");
    return (uint64_t)time.tv_sec * UINT64_C(1000000000) + (uint64_t)time.tv_nsec;
}

static uint64_t run_backend(workload *work, enum backend selected, uint64_t *cpu_elapsed) {
    const uint64_t cpu_start = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    const uint64_t start = clock_ns(CLOCK_MONOTONIC_RAW);
    volatile float sink = 0.0f;
    for (uint64_t token = 0; token < TOKENS; ++token) {
        const float *activation = work->activations + token * INPUT_WIDTH;
        int status;
        if (selected == SCALAR_ASM) {
            status = inkling_bf16_project_range_scalar(&work->view, activation, INPUT_WIDTH,
                                                       work->output);
        } else if (selected == SSE2_ASM) {
            status = inkling_bf16_project_range_sse2(&work->view, activation, INPUT_WIDTH,
                                                     work->output);
        } else {
            status = bf16_f32_project_range_oracle(work->matrix, activation, INPUT_WIDTH, ROWS,
                                                   work->output);
        }
        if (status != 0) fail("projection rejected fixed benchmark inputs");
        sink += work->output[token % ROWS];
    }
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
    float *output = (float *)malloc((size_t)ROWS * sizeof(float));
    float *scalar = (float *)malloc((size_t)ROWS * sizeof(float));
    if (!matrix || !activations || !expected || !output || !scalar) fail("allocation failed");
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
        const float *reference = expected + token * ROWS;
        float *grouped = (float *)malloc((size_t)ROWS * sizeof(float));
        if (!grouped) fail("preflight allocation failed");
        if (inkling_bf16_project_range_scalar(&work.view, activation, INPUT_WIDTH, scalar) != 0 ||
            inkling_bf16_project_range_sse2(&work.view, activation, INPUT_WIDTH, output) != 0 ||
            bf16_f32_project_range_grouped_oracle(matrix, activation, INPUT_WIDTH, ROWS,
                                                  grouped) != 0)
            fail("preflight projection failed");
        for (uint64_t row = 0; row < ROWS; ++row) {
            if (!isfinite(output[row]) || !isfinite(scalar[row]) ||
                output[row] != grouped[row] || fabsf(output[row] - reference[row]) > 2e-4f ||
                fabsf(scalar[row] - reference[row]) > 2e-4f)
                fail("benchmark preflight parity failed");
        }
        free(grouped);
    }

    for (uint32_t i = 0; i < warmups; ++i) {
        uint64_t ignored;
        (void)run_backend(&work, SCALAR_ASM, &ignored);
        (void)run_backend(&work, SSE2_ASM, &ignored);
        (void)run_backend(&work, C_ORACLE, &ignored);
    }
    puts("sample\torder\tscalar_ns\tscalar_cpu_ns\tsse2_ns\tsse2_cpu_ns\tc_oracle_ns\tc_oracle_cpu_ns");
    for (uint32_t sample = 0; sample < samples; ++sample) {
        uint64_t wall[3];
        uint64_t cpu[3];
        enum backend order[3];
        if (sample % 3 == 0) {
            order[0] = SCALAR_ASM; order[1] = SSE2_ASM; order[2] = C_ORACLE;
        } else if (sample % 3 == 1) {
            order[0] = SSE2_ASM; order[1] = C_ORACLE; order[2] = SCALAR_ASM;
        } else {
            order[0] = C_ORACLE; order[1] = SCALAR_ASM; order[2] = SSE2_ASM;
        }
        for (int slot = 0; slot < 3; ++slot)
            wall[order[slot]] = run_backend(&work, order[slot], &cpu[order[slot]]);
        printf("%u\t%d-%d-%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\n", sample,
               order[0], order[1], order[2],
               (unsigned long long)wall[SCALAR_ASM], (unsigned long long)cpu[SCALAR_ASM],
               (unsigned long long)wall[SSE2_ASM], (unsigned long long)cpu[SSE2_ASM],
               (unsigned long long)wall[C_ORACLE], (unsigned long long)cpu[C_ORACLE]);
    }
    free(scalar);
    free(output);
    free(expected);
    free(activations);
    free(matrix);
    return 0;
}
