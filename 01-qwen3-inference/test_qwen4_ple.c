#define _POSIX_C_SOURCE 200809L

#include "../shared/qwen4_ple.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static qwen4_ple_table model_table(void) {
    qwen4_ple_table table = {0};
    static const uint32_t offsets[16] = {
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602,
        70000771, 80000960, 90001183, 100001412, 110001659, 120001912,
        130002173, 140002444, 150002747};
    static const uint32_t sizes[16] = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
        10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
        10000261, 10000271, 10000303, 10000339};
    uint32_t head;

    table.ngram_size = 3;
    table.heads_per_ngram = 8;
    table.head_count = 16;
    table.row_width = 128;
    table.element_size = 2;
    table.eos_token_id = 248044;
    table.table_rows = 160003584;
    table.tensor_data_offset = 192;
    table.multipliers[0] = UINT64_C(23703573157769);
    table.multipliers[1] = UINT64_C(20109073645365);
    table.multipliers[2] = UINT64_C(8052911324071);
    for (head = 0; head < 16; ++head) {
        table.head_offsets[head] = offsets[head];
        table.head_vocab_sizes[head] = sizes[head];
    }
    return table;
}

static int test_model_hash_vectors(void) {
    static const uint32_t context[3] = {12345, 6789, 54321};
    static const uint32_t expected[16] = {
        6166569, 11521376, 20257899, 32533289, 47571229, 54968272,
        62106496, 72726423, 87501066, 99000274, 104733235, 117056477,
        127141087, 135261729, 141092477, 159656236};
    qwen4_ple_table table = model_table();
    uint32_t rows[16] = {0};

    if (qwen4_ple_table_validate(&table, 40960917696) != QWEN4_PLE_OK)
        return fail("validate exact Qwen4 PLE metadata and GGUF file bounds");
    if (qwen4_ple_hash_rows(&table, context, 3, rows, 16) != QWEN4_PLE_OK ||
        memcmp(rows, expected, sizeof(expected)) != 0)
        return fail("Qwen4 PLE hash vector differs from pinned reference formula");
    return 0;
}

static int test_raw_row_extraction(void) {
    char path[] = "/tmp/llm-asm-qwen4-ple-XXXXXX";
    uint8_t file_bytes[49];
    readonly_file_region region = {0};
    qwen4_ple_table table = {0};
    const uint8_t *row = NULL;
    int descriptor = mkstemp(path);
    size_t index;

    if (descriptor < 0) return fail("create synthetic PLE table file");
    for (index = 0; index < sizeof(file_bytes); ++index)
        file_bytes[index] = (uint8_t)(index ^ 0x5a);
    if (write(descriptor, file_bytes, sizeof(file_bytes)) !=
            (ssize_t)sizeof(file_bytes) ||
        close(descriptor) != 0)
        return fail("write synthetic PLE table bytes");
    table.ngram_size = 2;
    table.heads_per_ngram = 1;
    table.head_count = 1;
    table.row_width = 4;
    table.element_size = 2;
    table.table_rows = 4;
    table.tensor_data_offset = 17;
    table.multipliers[0] = 3;
    table.multipliers[1] = 7;
    table.head_vocab_sizes[0] = 4;
    if (readonly_file_region_open(&region, path, 4, 1) !=
        READONLY_FILE_REGION_OK)
        return fail("map synthetic PLE table");
    if (qwen4_ple_get_row(&table, &region, 2, &row) != QWEN4_PLE_OK ||
        row != region.data + 33 || memcmp(row, file_bytes + 33, 8) != 0)
        return fail("raw encoded row address or bytes mismatch");
    if (qwen4_ple_get_row(&table, &region, 4, &row) != QWEN4_PLE_BOUNDS)
        return fail("out-of-range table row accepted");
    if (readonly_file_region_close(&region) != READONLY_FILE_REGION_OK ||
        unlink(path) != 0)
        return fail("close or unlink synthetic PLE table");
    return 0;
}

static int test_invalid_ranges(void) {
    qwen4_ple_table table = model_table();
    uint32_t context[3] = {1, 2, 3};
    uint32_t rows[16];

    table.head_offsets[15] = UINT32_MAX;
    if (qwen4_ple_table_validate(&table, 40960917696) != QWEN4_PLE_BOUNDS)
        return fail("invalid head range accepted");
    table = model_table();
    if (qwen4_ple_hash_rows(&table, context, 2, rows, 16) !=
            QWEN4_PLE_INVALID ||
        qwen4_ple_hash_rows(&table, context, 3, rows, 15) !=
            QWEN4_PLE_INVALID)
        return fail("short context or output buffer accepted");
    if (qwen4_ple_table_validate(&table, 40960917695) != QWEN4_PLE_BOUNDS)
        return fail("truncated GGUF file range accepted");
    return 0;
}

static int test_context_normalization(void) {
    const int32_t previous[2] = {248044, 11};
    const int32_t ordinary[2] = {8, 9};
    const int32_t missing[2] = {8, -1};
    uint32_t context[3] = {0};

    if (qwen4_ple_build_context(7, previous, 2, 248044, 3, context, 3) !=
            QWEN4_PLE_OK ||
        context[0] != 7 || context[1] != 248044 || context[2] != 248044)
        return fail("EOS predecessor did not reset older n-gram history");
    if (qwen4_ple_build_context(248044, ordinary, 2, 248044, 3, context, 3) !=
            QWEN4_PLE_OK ||
        context[0] != 248044 || context[1] != 8 || context[2] != 9)
        return fail("current EOS incorrectly reset its own predecessor history");
    if (qwen4_ple_build_context(7, missing, 2, 248044, 3, context, 3) !=
            QWEN4_PLE_OK ||
        context[0] != 7 || context[1] != 8 || context[2] != 248044)
        return fail("missing predecessor did not pad remaining history with EOS");
    if (qwen4_ple_build_context(7, NULL, 0, 248044, 3, context, 3) !=
            QWEN4_PLE_OK ||
        context[1] != 248044 || context[2] != 248044)
        return fail("short sequence did not pad history with EOS");
    return 0;
}

static int verify_model_file_row(const char *path) {
    static const uint32_t context[3] = {151644, 872, 198};
    qwen4_ple_table table = model_table();
    readonly_file_region region = {0};
    uint32_t rows[16] = {0};
    const uint8_t *row = NULL;
    uint64_t hash = UINT64_C(14695981039346656037);
    size_t index;

    if (readonly_file_region_open(&region, path, 11, 1) !=
        READONLY_FILE_REGION_OK)
        return fail("open actual Qwen4 n-gram shard read-only");
    if (region.size != 40960917696 ||
        qwen4_ple_table_validate(&table, region.size) != QWEN4_PLE_OK ||
        qwen4_ple_hash_rows(&table, context, 3, rows, 16) != QWEN4_PLE_OK ||
        rows[0] != 4921427 ||
        qwen4_ple_get_row(&table, &region, rows[0], &row) != QWEN4_PLE_OK) {
        (void)readonly_file_region_close(&region);
        return fail("actual Qwen4 shard metadata or indexed row bounds mismatch");
    }
    for (index = 0; index < 256; ++index) {
        hash ^= row[index];
        hash *= UINT64_C(1099511628211);
    }
    printf("actual_shard_bytes=%zu tensor_data_offset=%llu row=%u row_bytes=256 fnv64=%016llx\n",
           region.size, (unsigned long long)table.tensor_data_offset, rows[0],
           (unsigned long long)hash);
    if (readonly_file_region_close(&region) != READONLY_FILE_REGION_OK)
        return fail("close actual Qwen4 n-gram shard mapping");
    return 0;
}

int main(int argc, char **argv) {
    if (test_model_hash_vectors() || test_raw_row_extraction() ||
        test_invalid_ranges() || test_context_normalization())
        return 1;
    if (argc > 2) return fail("usage: test_qwen4_ple [actual-ngram-gguf]");
    if (argc == 2 && verify_model_file_row(argv[1])) return 1;
    puts("Qwen4 PLE hash and row extraction: PASS");
    return 0;
}
