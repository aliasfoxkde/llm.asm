#define _POSIX_C_SOURCE 200809L
#include "inkling_bf16_runtime.h"

#include <cpuid.h>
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
enum backend { REPEATED_SINGLE, VARIABLE_BATCH };
enum cache_state { WARM_CACHE, COLD_WEIGHTS };

enum { CPUID_FEAT_EDX_CLFLUSH = 1u << 19 };

static const uint16_t *matrix_base;
static size_t matrix_bytes;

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

static void flush_weights(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || !(edx & CPUID_FEAT_EDX_CLFLUSH))
        fail("CPU does not report CLFLUSH support");
    const size_t line_bytes = (size_t)((ebx >> 8) & 0xffu) * 8u;
    if (!line_bytes || (line_bytes & (line_bytes - 1)) != 0)
        fail("CPU reports an invalid CLFLUSH line size");
    uintptr_t first = (uintptr_t)matrix_base & ~(uintptr_t)(line_bytes - 1);
    uintptr_t end = (uintptr_t)matrix_base + matrix_bytes;
    for (uintptr_t address = first; address < end; address += line_bytes)
        __asm__ volatile("clflush (%0)" : : "r"(address) : "memory");
    __asm__ volatile("mfence" : : : "memory");
}

static void execute(const inkling_bf16_tensor_range *view, const float *activations,
                    float *outputs, enum backend selected) {
    if (selected == VARIABLE_BATCH) {
        if (inkling_bf16_project_batch_sse2(view, activations, INPUT_WIDTH,
                                            TOKENS, outputs) != 0)
            fail("variable-batch projection rejected inputs");
        return;
    }
    for (uint64_t token = 0; token < TOKENS; ++token) {
        if (inkling_bf16_project_range(view, activations + token * INPUT_WIDTH,
                                       INPUT_WIDTH, outputs + token * ROWS) != 0)
            fail("single-token projection rejected inputs");
    }
}

static uint64_t measure(const inkling_bf16_tensor_range *view, const float *activations,
                        float *outputs, enum backend selected, enum cache_state cache,
                        uint64_t *cpu_elapsed) {
    if (cache == COLD_WEIGHTS) {
        flush_weights();
    } else {
        execute(view, activations, outputs, selected);
    }
    const uint64_t cpu_start = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    const uint64_t start = clock_ns(CLOCK_MONOTONIC_RAW);
    execute(view, activations, outputs, selected);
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

    matrix_bytes = (size_t)INPUT_WIDTH * ROWS * sizeof(uint16_t);
    uint16_t *matrix = (uint16_t *)malloc(matrix_bytes);
    float *activations = (float *)malloc((size_t)TOKENS * INPUT_WIDTH * sizeof(float));
    float *expected = (float *)malloc((size_t)TOKENS * ROWS * sizeof(float));
    float *outputs = (float *)malloc((size_t)TOKENS * ROWS * sizeof(float));
    float *reference = (float *)malloc((size_t)ROWS * sizeof(float));
    if (!matrix || !activations || !expected || !outputs || !reference)
        fail("allocation failed");
    matrix_base = matrix;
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
    execute(&view, activations, outputs, VARIABLE_BATCH);
    for (uint64_t token = 0; token < TOKENS; ++token) {
        const float *activation = activations + token * INPUT_WIDTH;
        const float *actual = outputs + token * ROWS;
        if (bf16_f32_project_range_grouped_oracle(matrix, activation, INPUT_WIDTH, ROWS,
                                                  reference) != 0)
            fail("grouped C oracle failed");
        for (uint64_t row = 0; row < ROWS; ++row) {
            if (!isfinite(actual[row]) || actual[row] != reference[row] ||
                fabsf(actual[row] - expected[token * ROWS + row]) > 2e-4f)
                fail("cache benchmark preflight parity failed");
        }
    }

    for (uint32_t i = 0; i < warmups; ++i) {
        uint64_t ignored;
        (void)measure(&view, activations, outputs, REPEATED_SINGLE, WARM_CACHE, &ignored);
        (void)measure(&view, activations, outputs, VARIABLE_BATCH, WARM_CACHE, &ignored);
        (void)measure(&view, activations, outputs, REPEATED_SINGLE, COLD_WEIGHTS, &ignored);
        (void)measure(&view, activations, outputs, VARIABLE_BATCH, COLD_WEIGHTS, &ignored);
    }

    puts("sample\twarm_single_ns\twarm_single_cpu_ns\twarm_batch_ns\twarm_batch_cpu_ns\tcold_single_ns\tcold_single_cpu_ns\tcold_batch_ns\tcold_batch_cpu_ns");
    for (uint32_t sample = 0; sample < samples; ++sample) {
        uint64_t wall[4], cpu[4];
        enum backend backends[4] = {REPEATED_SINGLE, VARIABLE_BATCH,
                                    REPEATED_SINGLE, VARIABLE_BATCH};
        enum cache_state caches[4] = {WARM_CACHE, WARM_CACHE,
                                      COLD_WEIGHTS, COLD_WEIGHTS};
        const uint32_t rotate = sample % 4;
        for (uint32_t slot = 0; slot < 4; ++slot) {
            const uint32_t index = (slot + rotate) % 4;
            wall[index] = measure(&view, activations, outputs, backends[index],
                                  caches[index], &cpu[index]);
        }
        printf("%u\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\n", sample,
               (unsigned long long)wall[0], (unsigned long long)cpu[0],
               (unsigned long long)wall[1], (unsigned long long)cpu[1],
               (unsigned long long)wall[2], (unsigned long long)cpu[2],
               (unsigned long long)wall[3], (unsigned long long)cpu[3]);
    }

    free(reference);
    free(outputs);
    free(expected);
    free(activations);
    free(matrix);
    return 0;
}
