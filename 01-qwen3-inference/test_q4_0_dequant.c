#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern void dequant_row_q4_0_scalar_safe(const void *row, float *out,
                                          uint64_t cols);

int main(void) {
    uint32_t cols;
    if (fread(&cols, sizeof(cols), 1, stdin) != 1 || !cols || cols > 65536 || cols % 32)
        return 2;
    size_t packed_bytes = (size_t)(cols / 32) * 18;
    unsigned char *packed = malloc(packed_bytes);
    float *out = malloc((size_t)cols * sizeof(*out));
    if (!packed || !out) return 3;
    if (fread(packed, 1, packed_bytes, stdin) != packed_bytes) return 2;
    dequant_row_q4_0_scalar_safe(packed, out, cols);
    int ok = fwrite(out, sizeof(*out), cols, stdout) == cols;
    free(out);
    free(packed);
    return ok ? 0 : 4;
}
