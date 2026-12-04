#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern const void *tensor_metadata_find(const void *table, uint32_t n_layers,
                                        uint32_t tensor_id, int32_t layer);
extern uint32_t tensor_metadata_same_format(const void *table, uint32_t n_layers,
                                             uint32_t id_a, int32_t layer_a,
                                             uint32_t id_b, int32_t layer_b);

typedef struct __attribute__((packed)) {
    uint32_t id;
    int32_t layer;
    uint16_t dtype;
    uint16_t layout;
    uint32_t rank;
    uint32_t dims[2];
    uint64_t offset;
    uint64_t length;
} descriptor;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t version;
    uint16_t header_bytes;
    uint32_t entry_bytes;
    uint32_t count;
    descriptor entries[2 + 28 * 11 + 1];
} table;

static int build_table(table *t, uint32_t layers, int untied) {
    memset(t, 0, sizeof(*t));
    t->magic = 0x444D5441;
    t->version = 1;
    t->header_bytes = 16;
    t->entry_bytes = 40;
    t->count = 2 + layers * 11 + (uint32_t)untied;
    uint32_t i = 0;
    t->entries[i++].id = 1;
    t->entries[0].layer = -1;
    for (uint32_t layer = 0; layer < layers; layer++) {
        for (uint32_t id = 2; id <= 12; id++) {
            t->entries[i].id = id;
            t->entries[i].dtype = (id == 6 || id == 10) ? 3 : 2;
            t->entries[i].layout = (id == 6 || id == 10) ? 4 : 2;
            t->entries[i++].layer = (int32_t)layer;
        }
    }
    t->entries[i].id = 13;
    t->entries[i++].layer = -1;
    if (untied) {
        t->entries[i].id = 14;
        t->entries[i++].layer = -1;
    }
    return i == t->count;
}

static int check(uint32_t layers, int untied) {
    table t;
    if (!build_table(&t, layers, untied)) return 0;
    if (tensor_metadata_find(&t, layers, 1, -1) != &t.entries[0]) return 0;
    for (uint32_t layer = 0; layer < layers; layer++) {
        for (uint32_t id = 2; id <= 12; id++) {
            uint32_t index = 1 + layer * 11 + id - 2;
            if (tensor_metadata_find(&t, layers, id, (int32_t)layer) !=
                &t.entries[index]) return 0;
        }
    }
    uint32_t final_index = 1 + layers * 11;
    if (tensor_metadata_find(&t, layers, 13, -1) != &t.entries[final_index]) return 0;
    if (untied && tensor_metadata_find(&t, layers, 14, -1) !=
                  &t.entries[final_index + 1]) return 0;
    if (tensor_metadata_find(&t, layers, 2, (int32_t)layers) != NULL) return 0;
    if (tensor_metadata_find(&t, layers, 2, -1) != NULL) return 0;
    if (tensor_metadata_find(&t, layers, 13, 0) != NULL) return 0;
    if (tensor_metadata_find(&t, layers, 15, -1) != NULL) return 0;
    if (!tensor_metadata_same_format(&t, layers, 7, 0, 8, 0)) return 0;
    if (tensor_metadata_same_format(&t, layers, 6, 0, 7, 0)) return 0;
    if (tensor_metadata_same_format(&t, layers, 6, 0, 10, 0) != 1) return 0;
    if (tensor_metadata_same_format(&t, layers, 10, 0, 11, 0) != 0) return 0;
    if (tensor_metadata_same_format(&t, layers, 7, 0, 7, (int32_t)layers) != 0) return 0;
    return 1;
}

int main(void) {
    if (!check(1, 0) || !check(1, 1) || !check(3, 0) || !check(3, 1) ||
        !check(28, 0) || !check(28, 1)) {
        fputs("FAIL tensor descriptor identity lookup\n", stderr);
        return 1;
    }
    puts("PASS tensor descriptor identity lookup: 1/3/28 layers, tied/untied");
    return 0;
}
