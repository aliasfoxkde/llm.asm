#include "../shared/inkling_iq4_nl_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int iq4_nl_q8_0_projection_oracle(const uint8_t *, const uint8_t *, uint64_t, float *);
extern int iq4_nl_quantize_q8_0_ref(const float *, uint64_t, uint8_t *);
extern int inkling_iq4_nl_quantize_q8_0(const float *, uint64_t, void *, uint64_t);

enum { MAX_BLOCKS = 4096, MAX_ROWS = 65536 };

static int read_exact(void *buffer, size_t length) {
    uint8_t *p = buffer;
    while (length) { size_t n = fread(p, 1, length, stdin); if (!n) return 0; p += n; length -= n; }
    return 1;
}

static int quantize(int source_oracle) {
    uint32_t nblocks;
    if (!read_exact(&nblocks, 4) || !nblocks || nblocks > MAX_BLOCKS) return 2;
    float *input = malloc((size_t)nblocks * 32 * sizeof(float));
    uint8_t *output = malloc((size_t)nblocks * 34);
    if (!input || !output) return 3;
    if (!read_exact(input, (size_t)nblocks * 32 * sizeof(float))) return 4;
    const int status = source_oracle
        ? iq4_nl_quantize_q8_0_ref(input, nblocks, output)
        : inkling_iq4_nl_quantize_q8_0(input, (uint64_t)nblocks * 32, output,
                                       (uint64_t)nblocks * 34);
    if (status) return 4;
    const int ok = fwrite(output, 1, (size_t)nblocks * 34, stdout) == (size_t)nblocks * 34;
    free(output); free(input); return ok ? 0 : 5;
}

static int invalid_cases(void) {
    uint8_t w[18] = {0}, x[34] = {0}; float out = 0;
    inkling_iq4_nl_tensor_range v = {20, 2, {32, 1}, 18, 0, 1, 18, w};
    if (inkling_iq4_nl_project_range(&v, x, 1, &out)) return 0;
    if (!inkling_iq4_nl_project_range(&v, x, 2, &out)) return 0;
    float input[32] = {0}; uint8_t packed[34] = {0};
    if (inkling_iq4_nl_quantize_q8_0(input, 32, packed, 34)) return 0;
    if (!inkling_iq4_nl_quantize_q8_0(NULL, 32, packed, 34) ||
        !inkling_iq4_nl_quantize_q8_0(input, 0, packed, 0) ||
        !inkling_iq4_nl_quantize_q8_0(input, 31, packed, 34) ||
        !inkling_iq4_nl_quantize_q8_0(input, 32, packed, 33) ||
        !inkling_iq4_nl_quantize_q8_0(input, 32, NULL, 34)) return 0;
    v.ggml_type_id = 12;
    if (!inkling_iq4_nl_project_range(&v, x, 1, &out)) return 0;
    v.ggml_type_id = 20; v.rank = 1;
    if (!inkling_iq4_nl_project_range(&v, x, 1, &out)) return 0;
    v.rank = 2; v.dimensions[0] = 31;
    if (!inkling_iq4_nl_project_range(&v, x, 1, &out)) return 0;
    v.dimensions[0] = 32; v.tensor_byte_size++;
    if (!inkling_iq4_nl_project_range(&v, x, 1, &out)) return 0;
    v.tensor_byte_size = 18; v.first_row = 1;
    if (!inkling_iq4_nl_project_range(&v, x, 1, &out)) return 0;
    v.first_row = 0; v.payload_byte_size++;
    if (!inkling_iq4_nl_project_range(&v, x, 1, &out)) return 0;
    v.payload_byte_size = 18;
    if (!inkling_iq4_nl_project_range_isa(&v, x, 1, &out,
            (inkling_iq4_nl_isa)99)) return 0;
    return inkling_iq4_nl_project_range(NULL, x, 1, &out) &&
           inkling_iq4_nl_project_range(&v, NULL, 1, &out) &&
           inkling_iq4_nl_project_range(&v, x, 1, NULL);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--invalid") == 0) return invalid_cases() ? 0 : 6;
    if (argc == 2 && strcmp(argv[1], "--quantize") == 0) return quantize(0);
    if (argc == 2 && strcmp(argv[1], "--quantize-oracle") == 0) return quantize(1);
    if (argc != 1) return 2;
    uint32_t nblocks; uint64_t rows, first, count, payload_bytes;
    if (!read_exact(&nblocks, 4) || !read_exact(&rows, 8) || !read_exact(&first, 8) ||
        !read_exact(&count, 8) || !read_exact(&payload_bytes, 8) || !nblocks ||
        nblocks > MAX_BLOCKS || !rows || rows > MAX_ROWS || !count || count > rows) return 2;
    const uint64_t row_bytes = (uint64_t)nblocks * 18;
    if (count > SIZE_MAX / row_bytes || payload_bytes != count * row_bytes) return 2;
    uint8_t *iq4 = malloc((size_t)payload_bytes), *q8 = malloc((size_t)nblocks * 34);
    float *assembly = calloc((size_t)count, sizeof(float));
    float *scalar = calloc((size_t)count, sizeof(float));
    float *ssse3 = calloc((size_t)count, sizeof(float));
    float *reference = calloc((size_t)count, sizeof(float));
    if (!iq4 || !q8 || !assembly || !scalar || !ssse3 || !reference) return 3;
    if (!read_exact(iq4, (size_t)payload_bytes) || !read_exact(q8, (size_t)nblocks * 34)) return 2;
    inkling_iq4_nl_tensor_range v = {20, 2, {nblocks * 32ull, rows}, rows * row_bytes,
        first, count, payload_bytes, iq4};
    if (inkling_iq4_nl_project_range(&v, q8, nblocks, assembly) ||
        inkling_iq4_nl_project_range_isa(&v, q8, nblocks, scalar,
                                         INKLING_IQ4_NL_ISA_SCALAR) ||
        inkling_iq4_nl_project_range_isa(&v, q8, nblocks, ssse3,
                                         INKLING_IQ4_NL_ISA_SSSE3)) return 4;
    if (memcmp(scalar, ssse3, (size_t)count * sizeof(float)) != 0 ||
        memcmp(scalar, assembly, (size_t)count * sizeof(float)) != 0) {
        fprintf(stderr, "ISA mismatch: scalar=%g SSSE3=%g auto=%g\n",
                scalar[0], ssse3[0], assembly[0]);
        return 6;
    }
    for (uint64_t i = 0; i < count; ++i)
        if (iq4_nl_q8_0_projection_oracle(iq4 + i * row_bytes, q8, nblocks, &reference[i])) return 4;
    for (uint64_t i = 0; i < count; ++i) {
        float pair[2] = {assembly[i], reference[i]};
        if (fwrite(pair, sizeof(float), 2, stdout) != 2) return 5;
    }
    free(reference); free(ssse3); free(scalar); free(assembly); free(q8); free(iq4); return 0;
}
