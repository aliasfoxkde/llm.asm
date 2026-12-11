#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef uint64_t CUdeviceptr;
typedef void *CUmodule;
typedef void *CUfunction;

enum {
    CUDA_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19,
    CUDA_ATTRIBUTE_PAGEABLE_HOST_TABLES = 100,
    CUDA_ATTRIBUTE_READ_ONLY_HOST_REGISTER = 113,
    CUDA_MEMHOSTREGISTER_PORTABLE = 0x01,
    CUDA_MEMHOSTREGISTER_DEVICEMAP = 0x02,
    CUDA_MEMHOSTREGISTER_READ_ONLY = 0x08,
    CUDA_CONTEXT_MAP_HOST = 0x08,
    PAGE_BYTES = 4096,
    ROW_BYTES = 256,
    ROW_WORDS = ROW_BYTES / 4,
    TENSOR_OFFSET = 192,
    TABLE_ROWS = 160003584,
    MAX_QUERY_ROWS = 8192,
    SAMPLE_COUNT = 9,
    CUDA_THREADS = 128
};

typedef struct {
    void *library;
    CUresult (*init)(unsigned int);
    CUresult (*device_get)(CUdevice *, int);
    CUresult (*device_get_name)(char *, int, CUdevice);
    CUresult (*device_get_attribute)(int *, int, CUdevice);
    CUresult (*context_create)(CUcontext *, unsigned int, CUdevice);
    CUresult (*context_destroy)(CUcontext);
    CUresult (*mem_alloc)(CUdeviceptr *, size_t);
    CUresult (*mem_free)(CUdeviceptr);
    CUresult (*copy_h_to_d)(CUdeviceptr, const void *, size_t);
    CUresult (*copy_d_to_h)(void *, CUdeviceptr, size_t);
    CUresult (*host_register)(void *, size_t, unsigned int);
    CUresult (*host_unregister)(void *);
    CUresult (*host_get_device_pointer)(CUdeviceptr *, CUdeviceptr,
                                        unsigned int);
    CUresult (*module_load_data)(CUmodule *, const void *);
    CUresult (*module_get_function)(CUfunction *, CUmodule, const char *);
    CUresult (*module_unload)(CUmodule);
    CUresult (*launch_kernel)(CUfunction, unsigned int, unsigned int,
                              unsigned int, unsigned int, unsigned int,
                              unsigned int, unsigned int, void *, void **,
                              void **);
    CUresult (*context_synchronize)(void);
    CUresult (*get_error_name)(CUresult, const char **);
    CUresult (*get_error_string)(CUresult, const char **);
} cuda_driver;

#define LOAD_SYMBOL(driver, member, symbol)                                   \
    do {                                                                       \
        *(void **)(&(driver)->member) = dlsym((driver)->library, symbol);      \
        if (!(driver)->member) {                                               \
            fprintf(stderr, "missing Driver API symbol: %s\n", symbol);      \
            return 0;                                                          \
        }                                                                      \
    } while (0)

static const char mapped_row_xor_ptx[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry mapped_row_xor(\n"
    " .param .u64 ptr0s, .param .u64 ptr1s, .param .u64 offsets,\n"
    " .param .u64 first_words, .param .u64 output, .param .u32 row_count\n"
    ") {\n"
    " .reg .pred %p<8>; .reg .b32 %r<24>; .reg .b64 %rd<12>;\n"
    " ld.param.u64 %rd1,[ptr0s]; ld.param.u64 %rd2,[ptr1s];\n"
    " ld.param.u64 %rd3,[offsets]; ld.param.u64 %rd4,[first_words];\n"
    " ld.param.u64 %rd5,[output]; ld.param.u32 %r1,[row_count];\n"
    " mov.u32 %r2,%tid.x; shr.u32 %r3,%r2,5;\n"
    " mov.u32 %r4,%ctaid.x; shl.b32 %r5,%r4,2; add.u32 %r6,%r5,%r3;\n"
    " setp.ge.u32 %p1,%r6,%r1; @%p1 bra ROW_DONE;\n"
    " and.b32 %r7,%r2,31; shl.b32 %r8,%r6,3;\n"
    " cvt.u64.u32 %rd6,%r8; add.u64 %rd7,%rd1,%rd6;\n"
    " ld.global.u64 %rd8,[%rd7]; add.u64 %rd7,%rd2,%rd6;\n"
    " ld.global.u64 %rd9,[%rd7]; shl.b32 %r8,%r6,2;\n"
    " cvt.u64.u32 %rd6,%r8; add.u64 %rd7,%rd3,%rd6;\n"
    " ld.global.u32 %r9,[%rd7]; add.u64 %rd7,%rd4,%rd6;\n"
    " ld.global.u32 %r10,[%rd7]; mov.u32 %r11,0;\n"
    " mov.u32 %r11,0; mov.u32 %r12,%r7;\n"
    " setp.lt.u32 %p2,%r12,%r10; @%p2 bra WORD0_FIRST;\n"
    " sub.u32 %r14,%r12,%r10; shl.b32 %r15,%r14,2;\n"
    " cvt.u64.u32 %rd10,%r15; add.u64 %rd11,%rd9,%rd10;\n"
    " bra WORD0_LOAD;\n"
    "WORD0_FIRST: shl.b32 %r15,%r12,2; add.u32 %r15,%r15,%r9;\n"
    " cvt.u64.u32 %rd10,%r15; add.u64 %rd11,%rd8,%rd10;\n"
    "WORD0_LOAD: ld.global.u32 %r16,[%rd11]; xor.b32 %r11,%r11,%r16;\n"
    " mov.u32 %r12,%r7; add.u32 %r12,%r12,32;\n"
    " setp.lt.u32 %p3,%r12,%r10; @%p3 bra WORD1_FIRST;\n"
    " sub.u32 %r14,%r12,%r10; shl.b32 %r15,%r14,2;\n"
    " cvt.u64.u32 %rd10,%r15; add.u64 %rd11,%rd9,%rd10;\n"
    " bra WORD1_LOAD;\n"
    "WORD1_FIRST: shl.b32 %r15,%r12,2; add.u32 %r15,%r15,%r9;\n"
    " cvt.u64.u32 %rd10,%r15; add.u64 %rd11,%rd8,%rd10;\n"
    "WORD1_LOAD: ld.global.u32 %r16,[%rd11]; xor.b32 %r11,%r11,%r16;\n"
    "REDUCE: shfl.sync.bfly.b32 %r17,%r11,16,31,-1;\n"
    " xor.b32 %r11,%r11,%r17; shfl.sync.bfly.b32 %r17,%r11,8,31,-1;\n"
    " xor.b32 %r11,%r11,%r17; shfl.sync.bfly.b32 %r17,%r11,4,31,-1;\n"
    " xor.b32 %r11,%r11,%r17; shfl.sync.bfly.b32 %r17,%r11,2,31,-1;\n"
    " xor.b32 %r11,%r11,%r17; shfl.sync.bfly.b32 %r17,%r11,1,31,-1;\n"
    " xor.b32 %r11,%r11,%r17; setp.ne.u32 %p6,%r7,0; @%p6 bra ROW_DONE;\n"
    " shl.b32 %r8,%r6,2; cvt.u64.u32 %rd6,%r8;\n"
    " add.u64 %rd7,%rd5,%rd6; st.global.u32 [%rd7],%r11;\n"
    "ROW_DONE: ret; }\n";

static int load_driver(cuda_driver *driver) {
    memset(driver, 0, sizeof(*driver));
    driver->library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver->library) {
        fprintf(stderr, "cannot load libcuda.so.1: %s\n", dlerror());
        return 0;
    }
    LOAD_SYMBOL(driver, init, "cuInit");
    LOAD_SYMBOL(driver, device_get, "cuDeviceGet");
    LOAD_SYMBOL(driver, device_get_name, "cuDeviceGetName");
    LOAD_SYMBOL(driver, device_get_attribute, "cuDeviceGetAttribute");
    LOAD_SYMBOL(driver, context_create, "cuCtxCreate_v2");
    LOAD_SYMBOL(driver, context_destroy, "cuCtxDestroy_v2");
    LOAD_SYMBOL(driver, mem_alloc, "cuMemAlloc_v2");
    LOAD_SYMBOL(driver, mem_free, "cuMemFree_v2");
    LOAD_SYMBOL(driver, copy_h_to_d, "cuMemcpyHtoD_v2");
    LOAD_SYMBOL(driver, copy_d_to_h, "cuMemcpyDtoH_v2");
    LOAD_SYMBOL(driver, host_register, "cuMemHostRegister_v2");
    LOAD_SYMBOL(driver, host_unregister, "cuMemHostUnregister");
    LOAD_SYMBOL(driver, host_get_device_pointer,
                "cuMemHostGetDevicePointer_v2");
    LOAD_SYMBOL(driver, module_load_data, "cuModuleLoadData");
    LOAD_SYMBOL(driver, module_get_function, "cuModuleGetFunction");
    LOAD_SYMBOL(driver, module_unload, "cuModuleUnload");
    LOAD_SYMBOL(driver, launch_kernel, "cuLaunchKernel");
    LOAD_SYMBOL(driver, context_synchronize, "cuCtxSynchronize");
    LOAD_SYMBOL(driver, get_error_name, "cuGetErrorName");
    LOAD_SYMBOL(driver, get_error_string, "cuGetErrorString");
    return 1;
}

static int driver_check(cuda_driver *driver, CUresult result,
                        const char *operation) {
    const char *name = NULL;
    const char *description = NULL;
    if (result == 0) return 1;
    (void)driver->get_error_name(result, &name);
    (void)driver->get_error_string(result, &description);
    fprintf(stderr, "%s failed: %s (%d): %s\n", operation,
            name ? name : "unknown CUDA error", result,
            description ? description : "no description");
    return 0;
}

static int compare_u64(const void *left, const void *right) {
    uint64_t a = *(const uint64_t *)left;
    uint64_t b = *(const uint64_t *)right;
    return (a > b) - (a < b);
}

static size_t deduplicate_u64(uint64_t *values, size_t count) {
    size_t read_index;
    size_t write_index = 0;
    if (!count) return 0;
    qsort(values, count, sizeof(*values), compare_u64);
    for (read_index = 0; read_index < count; ++read_index) {
        if (!write_index || values[read_index] != values[write_index - 1])
            values[write_index++] = values[read_index];
    }
    return write_index;
}

static size_t find_page(const uint64_t *pages, size_t count, uint64_t page) {
    size_t low = 0;
    size_t high = count;
    while (low < high) {
        size_t middle = low + (high - low) / 2;
        if (pages[middle] < page) low = middle + 1;
        else high = middle;
    }
    return low < count && pages[low] == page ? low : count;
}

static int read_trace(const char *path, uint32_t *rows, size_t capacity,
                      size_t *row_count) {
    FILE *file = fopen(path, "r");
    unsigned long value;
    size_t count = 0;
    int scan_result;
    if (!file) {
        fprintf(stderr, "cannot open trace row list %s: %s\n", path,
                strerror(errno));
        return 0;
    }
    while ((scan_result = fscanf(file, "%lu", &value)) == 1) {
        if (count == capacity || value >= TABLE_ROWS) {
            fprintf(stderr, "trace row is out of bounds or exceeds capacity\n");
            fclose(file);
            return 0;
        }
        rows[count++] = (uint32_t)value;
    }
    if (scan_result != EOF || ferror(file)) {
        fprintf(stderr, "trace row list contains an invalid value\n");
        fclose(file);
        return 0;
    }
    if (fclose(file) != 0 || !count || count % 32 != 0) {
        fprintf(stderr, "trace must contain rows in complete warp groups\n");
        return 0;
    }
    *row_count = count;
    return 1;
}

static uint32_t row_checksum(const uint8_t *row) {
    uint32_t checksum = 0;
    size_t word;
    for (word = 0; word < ROW_WORDS; ++word) {
        uint32_t value;
        memcpy(&value, row + word * sizeof(value), sizeof(value));
        checksum ^= value;
    }
    return checksum;
}

static int copy_source_row(uint8_t *destination, const uint8_t *const *pages,
                           const uint64_t *page_numbers, size_t page_count,
                           uint64_t row) {
    uint64_t start = TENSOR_OFFSET + row * ROW_BYTES;
    uint64_t first_page = start / PAGE_BYTES;
    uint64_t last_page = (start + ROW_BYTES - 1) / PAGE_BYTES;
    size_t first_index = find_page(page_numbers, page_count, first_page);
    size_t second_index = find_page(page_numbers, page_count, last_page);
    size_t offset = (size_t)(start % PAGE_BYTES);
    size_t first_bytes = PAGE_BYTES - offset;

    if (first_index == page_count || second_index == page_count) return 0;
    if (first_bytes > ROW_BYTES) first_bytes = ROW_BYTES;
    memcpy(destination, pages[first_index] + offset, first_bytes);
    if (first_bytes < ROW_BYTES)
        memcpy(destination + first_bytes, pages[second_index],
               ROW_BYTES - first_bytes);
    return 1;
}

static uint64_t elapsed_ns(const struct timespec *start,
                           const struct timespec *end) {
    int64_t seconds = (int64_t)(end->tv_sec - start->tv_sec);
    int64_t nanoseconds = (int64_t)(end->tv_nsec - start->tv_nsec);
    return (uint64_t)(seconds * INT64_C(1000000000) + nanoseconds);
}

static void sort_u64(uint64_t *values, size_t count) {
    size_t i;
    for (i = 0; i < count; ++i) {
        size_t j;
        for (j = i + 1; j < count; ++j) {
            if (values[j] < values[i]) {
                uint64_t tmp = values[i];
                values[i] = values[j];
                values[j] = tmp;
            }
        }
    }
}

static int launch_rows(cuda_driver *driver, CUfunction function,
                       CUdeviceptr ptr0s, CUdeviceptr ptr1s,
                       CUdeviceptr offsets, CUdeviceptr first_words,
                       CUdeviceptr output, uint32_t count) {
    CUdeviceptr p0 = ptr0s;
    CUdeviceptr p1 = ptr1s;
    CUdeviceptr off = offsets;
    CUdeviceptr first = first_words;
    CUdeviceptr out = output;
    uint32_t rows = count;
    void *arguments[] = {&p0, &p1, &off, &first, &out, &rows};
    unsigned int blocks = count / 4;
    return driver_check(driver,
                        driver->launch_kernel(function, blocks, 1, 1,
                                              CUDA_THREADS, 1, 1, 0, NULL,
                                              arguments, NULL),
                        "cuLaunchKernel(mapped_row_xor)");
}

static int run_trace_benchmark(cuda_driver *driver, CUdevice device,
                               const char *table_path,
                               const char *trace_path) {
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction kernel = NULL;
    uint32_t *rows = NULL;
    uint32_t *expected = NULL;
    uint32_t *actual = NULL;
    uint64_t *pages = NULL;
    const uint8_t **page_sources = NULL;
    CUdeviceptr *page_aliases = NULL;
    CUdeviceptr *host_ptr0 = NULL;
    CUdeviceptr *host_ptr1 = NULL;
    uint32_t *host_offsets = NULL;
    uint32_t *host_first_words = NULL;
    CUdeviceptr *stage_ptrs = NULL;
    CUdeviceptr *stage_ptrs1 = NULL;
    uint32_t *stage_offsets = NULL;
    uint32_t *stage_first_words = NULL;
    uint8_t *pinned_stage = NULL;
    CUdeviceptr d_ptr0 = 0;
    CUdeviceptr d_ptr1 = 0;
    CUdeviceptr d_offsets = 0;
    CUdeviceptr d_first_words = 0;
    CUdeviceptr d_output = 0;
    CUdeviceptr d_stage = 0;
    size_t row_count = 0;
    size_t page_capacity = MAX_QUERY_ROWS * 2u;
    size_t page_count = 0;
    size_t pages_registered = 0;
    size_t source_pages_mapped = 0;
    size_t index;
    size_t query;
    size_t gather_bytes = 0;
    int can_map_host = 0;
    int pageable_host_tables = 0;
    int read_only_register = 0;
    unsigned int table_flags = CUDA_MEMHOSTREGISTER_DEVICEMAP;
    int stage_registered = 0;
    int table_fd = -1;
    uint64_t table_size = 0;
    int kernel_active = 0;
    int result = 1;
    uint64_t direct_times[SAMPLE_COUNT];
    uint64_t staged_times[SAMPLE_COUNT];
    uint64_t table_open_ns = 0;
    uint64_t row_prefault_ns = 0;
    uint64_t page_register_ns = 0;
    uint64_t source_page_map_ns = 0;
    uint64_t staging_register_ns = 0;
    char gpu_name[128] = {0};
    struct timespec setup_start;
    struct timespec setup_end;

    if (sysconf(_SC_PAGESIZE) != PAGE_BYTES) {
        fprintf(stderr, "trace benchmark requires 4096-byte pages\n");
        return 1;
    }
    if (!driver_check(driver, driver->device_get_name(gpu_name,
                                                      (int)sizeof(gpu_name),
                                                      device),
                      "cuDeviceGetName") ||
        !driver_check(driver, driver->device_get_attribute(
                                  &can_map_host,
                                  CUDA_ATTRIBUTE_CAN_MAP_HOST_MEMORY, device),
                      "cuDeviceGetAttribute(CAN_MAP_HOST_MEMORY)") ||
        !driver_check(driver, driver->device_get_attribute(
                                  &pageable_host_tables,
                                  CUDA_ATTRIBUTE_PAGEABLE_HOST_TABLES, device),
                      "cuDeviceGetAttribute(PAGEABLE_HOST_TABLES)") ||
        !driver_check(driver, driver->device_get_attribute(
                                  &read_only_register,
                                  CUDA_ATTRIBUTE_READ_ONLY_HOST_REGISTER, device),
                      "cuDeviceGetAttribute(READ_ONLY_HOST_REGISTER)"))
        return 1;
    if (!can_map_host || !read_only_register) {
        fprintf(stderr, "visible GPU lacks required read-only host mapping\n");
        return 1;
    }
    if (!pageable_host_tables) table_flags |= CUDA_MEMHOSTREGISTER_READ_ONLY;
    if (!driver_check(driver,
                      driver->context_create(&context, CUDA_CONTEXT_MAP_HOST,
                                             device),
                      "cuCtxCreate(MAP_HOST)"))
        return 1;

    rows = malloc(MAX_QUERY_ROWS * sizeof(*rows));
    if (!rows || !read_trace(trace_path, rows, MAX_QUERY_ROWS, &row_count))
        goto cleanup;
    gather_bytes = row_count * ROW_BYTES;
    expected = malloc(row_count * sizeof(*expected));
    actual = malloc(row_count * sizeof(*actual));
    pages = malloc(page_capacity * sizeof(*pages));
    page_aliases = malloc(page_capacity * sizeof(*page_aliases));
    page_sources = calloc(page_capacity, sizeof(*page_sources));
    host_ptr0 = malloc(row_count * sizeof(*host_ptr0));
    host_ptr1 = malloc(row_count * sizeof(*host_ptr1));
    host_offsets = malloc(row_count * sizeof(*host_offsets));
    host_first_words = malloc(row_count * sizeof(*host_first_words));
    stage_ptrs = malloc(row_count * sizeof(*stage_ptrs));
    stage_ptrs1 = malloc(row_count * sizeof(*stage_ptrs1));
    stage_offsets = calloc(row_count, sizeof(*stage_offsets));
    stage_first_words = malloc(row_count * sizeof(*stage_first_words));
    if (!expected || !actual || !pages || !page_aliases || !page_sources ||
        !host_ptr0 ||
        !host_ptr1 || !host_offsets || !host_first_words || !stage_ptrs ||
        !stage_ptrs1 || !stage_offsets || !stage_first_words) {
        fprintf(stderr, "trace benchmark host allocation failed\n");
        goto cleanup;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &setup_start) != 0) goto cleanup;
    struct stat table_stat;
    table_fd = open(table_path, O_RDONLY | O_CLOEXEC);
    if (table_fd < 0 || fstat(table_fd, &table_stat) != 0 ||
        !S_ISREG(table_stat.st_mode) || table_stat.st_size < 0) {
        fprintf(stderr, "cannot open or stat the selected Qwen4 PLE shard\n");
        goto cleanup;
    }
    table_size = (uint64_t)table_stat.st_size;
    if (table_size < (uint64_t)TENSOR_OFFSET +
                         (uint64_t)TABLE_ROWS * ROW_BYTES) {
        fprintf(stderr, "selected Qwen4 PLE shard is shorter than its table\n");
        goto cleanup;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &setup_end) != 0) goto cleanup;
    table_open_ns = elapsed_ns(&setup_start, &setup_end);

    if (clock_gettime(CLOCK_MONOTONIC, &setup_start) != 0) goto cleanup;
    for (query = 0; query < row_count; ++query) {
        uint64_t start = TENSOR_OFFSET + (uint64_t)rows[query] * ROW_BYTES;
        uint64_t end = start + ROW_BYTES - 1;
        uint64_t first_page = start / PAGE_BYTES;
        uint64_t last_page = end / PAGE_BYTES;
        if (end >= table_size || start % 4 != 0 ||
            last_page - first_page > 1) {
            fprintf(stderr, "trace row has invalid source byte range\n");
            goto cleanup;
        }
        pages[page_count++] = first_page;
        if (last_page != first_page) pages[page_count++] = last_page;
    }
    page_count = deduplicate_u64(pages, page_count);
    for (index = 0; index < page_count; ++index) {
        uint64_t file_offset = pages[index] * PAGE_BYTES;
        void *mapping = mmap(NULL, PAGE_BYTES, PROT_READ, MAP_PRIVATE,
                             table_fd, (off_t)file_offset);
        if (mapping == MAP_FAILED) {
            fprintf(stderr, "cannot map selected source page %zu: %s\n",
                    index, strerror(errno));
            goto cleanup;
        }
        page_sources[index] = mapping;
        source_pages_mapped++;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &setup_end) != 0) goto cleanup;
    source_page_map_ns = elapsed_ns(&setup_start, &setup_end);
    if (clock_gettime(CLOCK_MONOTONIC, &setup_start) != 0) goto cleanup;
    for (index = 0; index < page_count; ++index) {
        void *host_page = (void *)page_sources[index];
        CUdeviceptr alias = 0;
        if (!driver_check(driver,
                          driver->host_register(host_page, PAGE_BYTES,
                                                table_flags),
                          "cuMemHostRegister(Qwen4 PLE source page)"))
            goto cleanup;
        pages_registered++;
        if (!driver_check(driver,
                          driver->host_get_device_pointer(&alias,
                                                         (CUdeviceptr)host_page,
                                                         0),
                          "cuMemHostGetDevicePointer(Qwen4 PLE source page)"))
            goto cleanup;
        page_aliases[index] = alias;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &setup_end) != 0) goto cleanup;
    page_register_ns = elapsed_ns(&setup_start, &setup_end);

    if (clock_gettime(CLOCK_MONOTONIC, &setup_start) != 0) goto cleanup;
    for (query = 0; query < row_count; ++query) {
        uint8_t row_copy[ROW_BYTES];
        if (!copy_source_row(row_copy, page_sources, pages, page_count,
                             rows[query])) {
            fprintf(stderr, "cannot resolve row through selected source pages\n");
            goto cleanup;
        }
        expected[query] = row_checksum(row_copy);
    }
    if (clock_gettime(CLOCK_MONOTONIC, &setup_end) != 0) goto cleanup;
    row_prefault_ns = elapsed_ns(&setup_start, &setup_end);

    if (clock_gettime(CLOCK_MONOTONIC, &setup_start) != 0) goto cleanup;
    if (posix_memalign((void **)&pinned_stage, PAGE_BYTES, gather_bytes) != 0) {
        pinned_stage = NULL;
        fprintf(stderr, "could not allocate the bounded pinned gather buffer\n");
        goto cleanup;
    }
    if (!driver_check(driver,
                      driver->host_register(pinned_stage, gather_bytes,
                                            CUDA_MEMHOSTREGISTER_PORTABLE),
                      "cuMemHostRegister(gather staging)"))
        goto cleanup;
    stage_registered = 1;
    if (clock_gettime(CLOCK_MONOTONIC, &setup_end) != 0) goto cleanup;
    staging_register_ns = elapsed_ns(&setup_start, &setup_end);

    if (!driver_check(driver, driver->mem_alloc(&d_ptr0,
                                                row_count * sizeof(CUdeviceptr)),
                      "cuMemAlloc(direct pointers 0)") ||
        !driver_check(driver, driver->mem_alloc(&d_ptr1,
                                                row_count * sizeof(CUdeviceptr)),
                      "cuMemAlloc(direct pointers 1)") ||
        !driver_check(driver, driver->mem_alloc(&d_offsets,
                                                row_count * sizeof(uint32_t)),
                      "cuMemAlloc(direct offsets)") ||
        !driver_check(driver, driver->mem_alloc(&d_first_words,
                                                row_count * sizeof(uint32_t)),
                      "cuMemAlloc(direct first-word counts)") ||
        !driver_check(driver, driver->mem_alloc(&d_output,
                                                row_count * sizeof(uint32_t)),
                      "cuMemAlloc(output)") ||
        !driver_check(driver, driver->mem_alloc(&d_stage, gather_bytes),
                      "cuMemAlloc(staged rows)"))
        goto cleanup;

    for (query = 0; query < row_count; ++query) {
        uint64_t start = TENSOR_OFFSET + (uint64_t)rows[query] * ROW_BYTES;
        uint64_t first_page = start / PAGE_BYTES;
        uint64_t last_page = (start + ROW_BYTES - 1) / PAGE_BYTES;
        size_t first_index = find_page(pages, page_count, first_page);
        size_t second_index = find_page(pages, page_count, last_page);
        uint32_t offset = (uint32_t)(start % PAGE_BYTES);
        uint32_t first_bytes = PAGE_BYTES - offset;
        if (first_bytes > ROW_BYTES) first_bytes = ROW_BYTES;
        if (first_index == page_count || second_index == page_count ||
            first_bytes % 4 != 0) {
            fprintf(stderr, "registered source page lookup failed\n");
            goto cleanup;
        }
        host_ptr0[query] = page_aliases[first_index];
        host_ptr1[query] = page_aliases[second_index];
        host_offsets[query] = offset;
        host_first_words[query] = first_bytes / 4;
        stage_ptrs[query] = d_stage + query * ROW_BYTES;
        stage_ptrs1[query] = stage_ptrs[query];
        stage_first_words[query] = ROW_WORDS;
    }

    if (!driver_check(driver,
                      driver->copy_h_to_d(d_ptr0, host_ptr0,
                                          row_count * sizeof(CUdeviceptr)),
                      "cuMemcpyHtoD(direct pointers 0)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_ptr1, host_ptr1,
                                          row_count * sizeof(CUdeviceptr)),
                      "cuMemcpyHtoD(direct pointers 1)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_offsets, host_offsets,
                                          row_count * sizeof(uint32_t)),
                      "cuMemcpyHtoD(direct offsets)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_first_words, host_first_words,
                                          row_count * sizeof(uint32_t)),
                      "cuMemcpyHtoD(direct first-word counts)"))
        goto cleanup;

    if (!driver_check(driver,
                      driver->module_load_data(&module, mapped_row_xor_ptx),
                      "cuModuleLoadData(Qwen4 trace kernel)") ||
        !driver_check(driver,
                      driver->module_get_function(&kernel, module,
                                                  "mapped_row_xor"),
                      "cuModuleGetFunction(mapped_row_xor)"))
        goto cleanup;

    /* Warm both paths before collecting paired timed samples. */
    kernel_active = 1;
    if (!launch_rows(driver, kernel, d_ptr0, d_ptr1, d_offsets,
                     d_first_words, d_output, (uint32_t)row_count) ||
        !driver_check(driver, driver->context_synchronize(),
                      "cuCtxSynchronize(direct warmup)"))
        goto cleanup;
    kernel_active = 0;
    if (!driver_check(driver, driver->copy_d_to_h(actual, d_output,
                                                  row_count * sizeof(uint32_t)),
                      "cuMemcpyDtoH(direct warmup output)") ||
        memcmp(expected, actual, row_count * sizeof(uint32_t)) != 0) {
        fprintf(stderr, "direct mapped source-row parity failed\n");
        goto cleanup;
    }
    for (query = 0; query < row_count; ++query)
        if (!copy_source_row(pinned_stage + query * ROW_BYTES, page_sources,
                             pages, page_count, rows[query])) {
            fprintf(stderr, "cannot gather warmup row from selected pages\n");
            goto cleanup;
        }
    if (!driver_check(driver,
                      driver->copy_h_to_d(d_stage, pinned_stage, gather_bytes),
                      "cuMemcpyHtoD(staged warmup rows)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_ptr0, stage_ptrs,
                                          row_count * sizeof(CUdeviceptr)),
                      "cuMemcpyHtoD(staged pointers 0)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_ptr1, stage_ptrs1,
                                          row_count * sizeof(CUdeviceptr)),
                      "cuMemcpyHtoD(staged pointers 1)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_offsets, stage_offsets,
                                          row_count * sizeof(uint32_t)),
                      "cuMemcpyHtoD(staged offsets)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_first_words, stage_first_words,
                                          row_count * sizeof(uint32_t)),
                      "cuMemcpyHtoD(staged first-word counts)"))
        goto cleanup;
    kernel_active = 1;
    if (!launch_rows(driver, kernel, d_ptr0, d_ptr1, d_offsets,
                     d_first_words, d_output, (uint32_t)row_count) ||
        !driver_check(driver, driver->context_synchronize(),
                      "cuCtxSynchronize(staged warmup)"))
        goto cleanup;
    kernel_active = 0;
    if (!driver_check(driver, driver->copy_d_to_h(actual, d_output,
                                                  row_count * sizeof(uint32_t)),
                      "cuMemcpyDtoH(staged warmup output)") ||
        memcmp(expected, actual, row_count * sizeof(uint32_t)) != 0) {
        fprintf(stderr, "staged warmup parity failed\n");
        goto cleanup;
    }

    if (!driver_check(driver,
                      driver->copy_h_to_d(d_ptr0, host_ptr0,
                                          row_count * sizeof(CUdeviceptr)),
                      "cuMemcpyHtoD(direct trace pointers 0)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_ptr1, host_ptr1,
                                          row_count * sizeof(CUdeviceptr)),
                      "cuMemcpyHtoD(direct trace pointers 1)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_offsets, host_offsets,
                                          row_count * sizeof(uint32_t)),
                      "cuMemcpyHtoD(direct trace offsets)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_first_words, host_first_words,
                                          row_count * sizeof(uint32_t)),
                      "cuMemcpyHtoD(direct trace first-word counts)"))
        goto cleanup;

    for (index = 0; index < SAMPLE_COUNT; ++index) {
        struct timespec start;
        struct timespec end;
        if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) goto cleanup;
        kernel_active = 1;
        if (!launch_rows(driver, kernel, d_ptr0, d_ptr1, d_offsets,
                         d_first_words, d_output, (uint32_t)row_count) ||
            !driver_check(driver, driver->context_synchronize(),
                          "cuCtxSynchronize(direct trace sample)"))
            goto cleanup;
        kernel_active = 0;
        if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) goto cleanup;
        direct_times[index] = elapsed_ns(&start, &end);
    }
    if (!driver_check(driver, driver->copy_d_to_h(actual, d_output,
                                                  row_count * sizeof(uint32_t)),
                      "cuMemcpyDtoH(direct trace output)") ||
        memcmp(expected, actual, row_count * sizeof(uint32_t)) != 0) {
        fprintf(stderr, "direct trace checksum parity failed\n");
        goto cleanup;
    }

    if (!driver_check(driver,
                      driver->copy_h_to_d(d_ptr0, stage_ptrs,
                                          row_count * sizeof(CUdeviceptr)),
                      "cuMemcpyHtoD(staged pointers 0)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_ptr1, stage_ptrs1,
                                          row_count * sizeof(CUdeviceptr)),
                      "cuMemcpyHtoD(staged pointers 1)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_offsets, stage_offsets,
                                          row_count * sizeof(uint32_t)),
                      "cuMemcpyHtoD(staged offsets)") ||
        !driver_check(driver,
                      driver->copy_h_to_d(d_first_words, stage_first_words,
                                          row_count * sizeof(uint32_t)),
                      "cuMemcpyHtoD(staged first-word counts)"))
        goto cleanup;

    for (index = 0; index < SAMPLE_COUNT; ++index) {
        struct timespec start;
        struct timespec end;
        if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) goto cleanup;
        for (query = 0; query < row_count; ++query)
            if (!copy_source_row(pinned_stage + query * ROW_BYTES,
                                 page_sources, pages, page_count,
                                 rows[query])) {
                fprintf(stderr, "cannot gather timed row from selected pages\n");
                goto cleanup;
            }
        if (!driver_check(driver,
                          driver->copy_h_to_d(d_stage, pinned_stage,
                                              gather_bytes),
                          "cuMemcpyHtoD(staged trace rows)"))
            goto cleanup;
        kernel_active = 1;
        if (!launch_rows(driver, kernel, d_ptr0, d_ptr1, d_offsets,
                         d_first_words, d_output, (uint32_t)row_count) ||
            !driver_check(driver, driver->context_synchronize(),
                          "cuCtxSynchronize(staged trace sample)"))
            goto cleanup;
        kernel_active = 0;
        if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) goto cleanup;
        staged_times[index] = elapsed_ns(&start, &end);
    }
    if (!driver_check(driver, driver->copy_d_to_h(actual, d_output,
                                                  row_count * sizeof(uint32_t)),
                      "cuMemcpyDtoH(final output)"))
        goto cleanup;
    /* Last output is staged; restore direct input arrays to verify each route. */
    if (memcmp(expected, actual, row_count * sizeof(uint32_t)) != 0) {
        fprintf(stderr, "final staged checksum parity failed\n");
        goto cleanup;
    }
    sort_u64(direct_times, SAMPLE_COUNT);
    sort_u64(staged_times, SAMPLE_COUNT);
    printf("gpu=%s query_rows=%zu source_pages=%zu registered_bytes=%zu "
           "table_open_us=%.3f source_page_map_us=%.3f row_prefault_us=%.3f "
           "page_register_us=%.3f "
           "staging_register_us=%.3f "
           "gather_bytes=%zu direct_median_us=%.3f staged_h2d_median_us=%.3f "
           "direct_samples_ns=", gpu_name, row_count, page_count,
           page_count * (size_t)PAGE_BYTES,
           (double)table_open_ns / 1000.0,
           (double)source_page_map_ns / 1000.0,
           (double)row_prefault_ns / 1000.0,
           (double)page_register_ns / 1000.0,
           (double)staging_register_ns / 1000.0,
           gather_bytes,
           (double)direct_times[SAMPLE_COUNT / 2] / 1000.0,
           (double)staged_times[SAMPLE_COUNT / 2] / 1000.0);
    for (index = 0; index < SAMPLE_COUNT; ++index)
        printf("%s%llu", index ? "," : "",
               (unsigned long long)direct_times[index]);
    printf(" staged_samples_ns=");
    for (index = 0; index < SAMPLE_COUNT; ++index)
        printf("%s%llu", index ? "," : "",
               (unsigned long long)staged_times[index]);
    printf(" parity=PASS\n");
    result = 0;

cleanup:
    if (kernel_active) {
        if (driver->context_synchronize() != 0) result = 1;
        kernel_active = 0;
    }
    if (module && !driver_check(driver, driver->module_unload(module),
                                "cuModuleUnload(trace kernel)"))
        result = 1;
    if (d_stage && driver->mem_free(d_stage) != 0) result = 1;
    if (d_output && driver->mem_free(d_output) != 0) result = 1;
    if (d_first_words && driver->mem_free(d_first_words) != 0) result = 1;
    if (d_offsets && driver->mem_free(d_offsets) != 0) result = 1;
    if (d_ptr1 && driver->mem_free(d_ptr1) != 0) result = 1;
    if (d_ptr0 && driver->mem_free(d_ptr0) != 0) result = 1;
    while (pages_registered) {
        pages_registered--;
        if (!driver_check(driver,
                          driver->host_unregister((void *)page_sources[pages_registered]),
                          "cuMemHostUnregister(Qwen4 PLE source page)"))
            result = 1;
    }
    if (stage_registered &&
        !driver_check(driver, driver->host_unregister(pinned_stage),
                      "cuMemHostUnregister(gather staging)"))
        result = 1;
    free(pinned_stage);
    if (context && driver->context_destroy(context) != 0) result = 1;
    while (source_pages_mapped) {
        source_pages_mapped--;
        if (munmap((void *)page_sources[source_pages_mapped], PAGE_BYTES) != 0)
            result = 1;
    }
    if (table_fd >= 0 && close(table_fd) != 0) result = 1;
    free(stage_first_words);
    free(stage_offsets);
    free(stage_ptrs1);
    free(stage_ptrs);
    free(host_first_words);
    free(host_offsets);
    free(host_ptr1);
    free(host_ptr0);
    free(page_aliases);
    free(page_sources);
    free(pages);
    free(actual);
    free(expected);
    free(rows);
    return result;
}

int main(int argc, char **argv) {
    cuda_driver driver;
    CUdevice device;
    int result;
    if (argc != 3) {
        fprintf(stderr, "usage: %s <qwen4-ple-shard.gguf> <row-ids.txt>\n",
                argv[0]);
        return 2;
    }
    if (!load_driver(&driver)) return 1;
    if (!driver_check(&driver, driver.init(0), "cuInit") ||
        !driver_check(&driver, driver.device_get(&device, 0),
                      "cuDeviceGet(visible ordinal 0)")) {
        dlclose(driver.library);
        return 1;
    }
    result = run_trace_benchmark(&driver, device, argv[1], argv[2]);
    dlclose(driver.library);
    if (result == 0) puts("Qwen4 PLE trace mapped-read benchmark: PASS");
    return result;
}
