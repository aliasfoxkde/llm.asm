#define _GNU_SOURCE
#include "inkling_iq2_xxs_q8_k_runtime.h"
#include "inkling_iq4_nl_runtime.h"
#include "inkling_moe_aggregate.h"
#include "inkling_situ.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

enum {
    TOKEN_COUNT = 8,
    TOP_K = 8,
    EXPERT_COUNT = 128,
    GATE_INPUT_WIDTH = 2304,
    GATE_OUTPUT_WIDTH = 2304,
    GATE_WIDTH = 1152,
    DOWN_INPUT_WIDTH = 1152,
    DOWN_OUTPUT_WIDTH = 2304,
    ROUTE_COUNT = TOKEN_COUNT * TOP_K,
    IQ2_EXPERT_BYTES = GATE_OUTPUT_WIDTH * (GATE_INPUT_WIDTH / 256) * 66,
    IQ4_EXPERT_BYTES = DOWN_OUTPUT_WIDTH * (DOWN_INPUT_WIDTH / 32) * 18,
    Q8_K_BYTES = (GATE_INPUT_WIDTH / 256) * 292,
    Q8_0_BYTES = (DOWN_INPUT_WIDTH / 32) * 34,
    MAX_EXPERTS = 128
};

typedef struct {
    int32_t id;
    uint8_t *iq2;
    uint8_t *iq4;
} expert_weights;

typedef struct {
    double gate_up_ns;
    double situ_ns;
    double down_ns;
    double weighting_ns;
    double aggregate_ns;
    double total_ns;
    int cpu;
} sample;

typedef struct {
    uint32_t token_count;
    uint32_t top_k;
    uint32_t expert_count;
    uint32_t gate_input_width;
    uint32_t gate_output_width;
    uint32_t down_input_width;
    uint32_t down_output_width;
    uint32_t unique_expert_count;
    float *gate_input;
    int32_t *expert_ids;
    float *route_weights;
    expert_weights *experts;
    float *expected_gate;
    float *expected_situ;
    float *expected_down;
    float *expected_weighted;
    float *expected_output;
} benchmark_data;

typedef int (*route_operation)(void *context, size_t route);

typedef struct {
    route_operation operation;
    void *context;
    size_t begin;
    size_t end;
    int failed;
    int cpu;
} route_job;

typedef struct route_worker_pool route_worker_pool;

typedef struct {
    route_worker_pool *pool;
    unsigned index;
    int cpu;
} route_pool_worker;

struct route_worker_pool {
    unsigned worker_count;
    pthread_t *threads;
    route_pool_worker *workers;
    route_job *jobs;
    pthread_mutex_t mutex;
    pthread_cond_t work_ready;
    pthread_cond_t state_changed;
    uint64_t generation;
    unsigned initialized;
    unsigned completed;
    int stop;
    int initialization_failed;
};

typedef struct {
    const benchmark_data *data;
    const uint8_t *quantized_inputs;
    float *gate_output;
    inkling_iq2_xxs_isa isa;
} gate_up_context;

typedef struct {
    const benchmark_data *data;
    const float *situ_output;
    float *down_output;
    inkling_iq4_nl_isa isa;
} down_context;

static int route_cpu_ids[CPU_SETSIZE];
static size_t route_cpu_count;

static void fail(const char *message) {
    fprintf(stderr, "error: %s\n", message);
    exit(EXIT_FAILURE);
}

static void read_exact(FILE *stream, void *buffer, size_t bytes) {
    if (fread(buffer, 1, bytes, stream) != bytes) fail("truncated benchmark bundle");
}

static uint64_t monotonic_ns(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &now) != 0) fail("clock_gettime failed");
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static void *allocate(size_t count, size_t size) {
    if (!count || size > SIZE_MAX / count) fail("allocation size overflow");
    void *memory = malloc(count * size);
    if (!memory) fail("allocation failed");
    return memory;
}

static void load_array(FILE *stream, float *data, size_t count) {
    read_exact(stream, data, count * sizeof(*data));
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(data[i])) fail("non-finite value in benchmark bundle");
    }
}

static benchmark_data load_bundle(const char *path) {
    static const uint8_t magic[8] = {'P', '1', 'B', '4', '3', '6', '0', '1'};
    benchmark_data data = {0};
    FILE *stream = fopen(path, "rb");
    if (!stream) fail("could not open benchmark bundle");
    uint8_t actual_magic[8];
    read_exact(stream, actual_magic, sizeof(actual_magic));
    if (memcmp(actual_magic, magic, sizeof(magic)) != 0) fail("bad benchmark bundle magic");
    uint32_t header[8];
    read_exact(stream, header, sizeof(header));
    data.token_count = header[0];
    data.top_k = header[1];
    data.expert_count = header[2];
    data.gate_input_width = header[3];
    data.gate_output_width = header[4];
    data.down_input_width = header[5];
    data.down_output_width = header[6];
    data.unique_expert_count = header[7];
    if (data.token_count != TOKEN_COUNT || data.top_k != TOP_K ||
        data.expert_count != EXPERT_COUNT || data.gate_input_width != GATE_INPUT_WIDTH ||
        data.gate_output_width != GATE_OUTPUT_WIDTH || data.down_input_width != DOWN_INPUT_WIDTH ||
        data.down_output_width != DOWN_OUTPUT_WIDTH || !data.unique_expert_count ||
        data.unique_expert_count > MAX_EXPERTS) {
        fail("benchmark bundle dimensions differ from P1.436 contract");
    }

    data.gate_input = allocate(TOKEN_COUNT * GATE_INPUT_WIDTH, sizeof(float));
    data.expert_ids = allocate(ROUTE_COUNT, sizeof(int32_t));
    data.route_weights = allocate(ROUTE_COUNT, sizeof(float));
    data.experts = allocate(data.unique_expert_count, sizeof(expert_weights));
    load_array(stream, data.gate_input, TOKEN_COUNT * GATE_INPUT_WIDTH);
    read_exact(stream, data.expert_ids, ROUTE_COUNT * sizeof(int32_t));
    load_array(stream, data.route_weights, ROUTE_COUNT);
    for (size_t route = 0; route < ROUTE_COUNT; ++route) {
        if (data.expert_ids[route] < 0 || data.expert_ids[route] >= EXPERT_COUNT) {
            fail("invalid expert ID in bundle");
        }
    }
    for (uint32_t i = 0; i < data.unique_expert_count; ++i) {
        uint64_t gate_bytes = 0;
        uint64_t down_bytes = 0;
        read_exact(stream, &data.experts[i].id, sizeof(data.experts[i].id));
        read_exact(stream, &gate_bytes, sizeof(gate_bytes));
        read_exact(stream, &down_bytes, sizeof(down_bytes));
        if (data.experts[i].id < 0 || data.experts[i].id >= EXPERT_COUNT ||
            gate_bytes != IQ2_EXPERT_BYTES || down_bytes != IQ4_EXPERT_BYTES) {
            fail("invalid expert weight record");
        }
        data.experts[i].iq2 = allocate(IQ2_EXPERT_BYTES, 1);
        data.experts[i].iq4 = allocate(IQ4_EXPERT_BYTES, 1);
        read_exact(stream, data.experts[i].iq2, IQ2_EXPERT_BYTES);
        read_exact(stream, data.experts[i].iq4, IQ4_EXPERT_BYTES);
    }

    data.expected_gate = allocate(ROUTE_COUNT * GATE_OUTPUT_WIDTH, sizeof(float));
    data.expected_situ = allocate(ROUTE_COUNT * GATE_WIDTH, sizeof(float));
    data.expected_down = allocate(ROUTE_COUNT * DOWN_OUTPUT_WIDTH, sizeof(float));
    data.expected_weighted = allocate(ROUTE_COUNT * DOWN_OUTPUT_WIDTH, sizeof(float));
    data.expected_output = allocate(TOKEN_COUNT * DOWN_OUTPUT_WIDTH, sizeof(float));
    load_array(stream, data.expected_gate, ROUTE_COUNT * GATE_OUTPUT_WIDTH);
    load_array(stream, data.expected_situ, ROUTE_COUNT * GATE_WIDTH);
    load_array(stream, data.expected_down, ROUTE_COUNT * DOWN_OUTPUT_WIDTH);
    load_array(stream, data.expected_weighted, ROUTE_COUNT * DOWN_OUTPUT_WIDTH);
    load_array(stream, data.expected_output, TOKEN_COUNT * DOWN_OUTPUT_WIDTH);
    if (fgetc(stream) != EOF || ferror(stream)) fail("unexpected trailing bundle data");
    fclose(stream);
    return data;
}

static void free_bundle(benchmark_data *data) {
    for (uint32_t i = 0; i < data->unique_expert_count; ++i) {
        free(data->experts[i].iq2);
        free(data->experts[i].iq4);
    }
    free(data->expected_output);
    free(data->expected_weighted);
    free(data->expected_down);
    free(data->expected_situ);
    free(data->expected_gate);
    free(data->experts);
    free(data->route_weights);
    free(data->expert_ids);
    free(data->gate_input);
    memset(data, 0, sizeof(*data));
}

static const expert_weights *find_expert(const benchmark_data *data, int32_t id) {
    for (uint32_t i = 0; i < data->unique_expert_count; ++i) {
        if (data->experts[i].id == id) return &data->experts[i];
    }
    fail("route references an expert absent from bundle");
    return NULL;
}

static double max_abs_error(const float *actual, const float *expected, size_t count) {
    double maximum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(actual[i])) fail("benchmark output contains non-finite values");
        const double error = fabs((double)actual[i] - expected[i]);
        if (error > maximum) maximum = error;
    }
    return maximum;
}

static void run_route_range(route_job *job) {
    for (size_t route = job->begin; route < job->end; ++route) {
        if (job->operation(job->context, route) != 0) {
            job->failed = 1;
            break;
        }
    }
}

static void *run_route_job(void *opaque) {
    route_job *job = opaque;
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(job->cpu, &affinity);
    if (pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity) != 0) {
        job->failed = 1;
        return NULL;
    }
    run_route_range(job);
    return NULL;
}

static void *route_pool_thread(void *opaque) {
    route_pool_worker *worker = opaque;
    route_worker_pool *pool = worker->pool;
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(worker->cpu, &affinity);
    const int affinity_status = pthread_setaffinity_np(
        pthread_self(), sizeof(affinity), &affinity);

    pthread_mutex_lock(&pool->mutex);
    if (affinity_status != 0) pool->initialization_failed = 1;
    ++pool->initialized;
    pthread_cond_broadcast(&pool->state_changed);
    uint64_t observed_generation = 0;
    while (!pool->stop) {
        while (!pool->stop && pool->generation == observed_generation) {
            pthread_cond_wait(&pool->work_ready, &pool->mutex);
        }
        if (pool->stop) break;
        observed_generation = pool->generation;
        route_job *job = &pool->jobs[worker->index];
        pthread_mutex_unlock(&pool->mutex);
        run_route_range(job);
        pthread_mutex_lock(&pool->mutex);
        ++pool->completed;
        pthread_cond_broadcast(&pool->state_changed);
    }
    pthread_mutex_unlock(&pool->mutex);
    return NULL;
}

static void route_pool_stop(route_worker_pool *pool, unsigned started) {
    pthread_mutex_lock(&pool->mutex);
    pool->stop = 1;
    pthread_cond_broadcast(&pool->work_ready);
    pthread_mutex_unlock(&pool->mutex);
    for (unsigned worker = 0; worker < started; ++worker) {
        (void)pthread_join(pool->threads[worker], NULL);
    }
    pthread_cond_destroy(&pool->state_changed);
    pthread_cond_destroy(&pool->work_ready);
    pthread_mutex_destroy(&pool->mutex);
    free(pool->jobs);
    free(pool->workers);
    free(pool->threads);
    free(pool);
}

static route_worker_pool *route_pool_create(unsigned worker_count) {
    if (worker_count <= 1) return NULL;
    route_worker_pool *pool = allocate(1, sizeof(*pool));
    memset(pool, 0, sizeof(*pool));
    pool->worker_count = worker_count;
    pool->threads = allocate(worker_count - 1, sizeof(*pool->threads));
    pool->workers = allocate(worker_count - 1, sizeof(*pool->workers));
    pool->jobs = allocate(worker_count, sizeof(*pool->jobs));
    if (pthread_mutex_init(&pool->mutex, NULL) != 0 ||
        pthread_cond_init(&pool->work_ready, NULL) != 0 ||
        pthread_cond_init(&pool->state_changed, NULL) != 0) {
        fail("could not initialize persistent route pool synchronization");
    }
    unsigned started = 0;
    for (unsigned worker = 1; worker < worker_count; ++worker) {
        pool->workers[worker - 1] = (route_pool_worker){
            pool, worker, route_cpu_ids[worker]
        };
        const int status = pthread_create(&pool->threads[worker - 1], NULL,
                                          route_pool_thread,
                                          &pool->workers[worker - 1]);
        if (status != 0) {
            route_pool_stop(pool, started);
            fail("could not create persistent route worker");
        }
        ++started;
    }
    pthread_mutex_lock(&pool->mutex);
    while (pool->initialized != worker_count - 1) {
        pthread_cond_wait(&pool->state_changed, &pool->mutex);
    }
    const int initialization_failed = pool->initialization_failed;
    pthread_mutex_unlock(&pool->mutex);
    if (initialization_failed) {
        route_pool_stop(pool, started);
        fail("could not pin persistent route worker");
    }
    return pool;
}

static void route_pool_destroy(route_worker_pool *pool) {
    if (!pool) return;
    route_pool_stop(pool, pool->worker_count - 1);
}

static void run_routes_pool(size_t route_count, unsigned worker_count,
                            route_operation operation, void *context,
                            route_worker_pool *pool) {
    if (worker_count == 1) {
        route_job job = {operation, context, 0, route_count, 0, route_cpu_ids[0]};
        (void)run_route_job(&job);
        if (job.failed) fail("route operation failed");
        return;
    }
    if (!pool || pool->worker_count != worker_count) {
        fail("persistent route pool does not match worker count");
    }
    pthread_mutex_lock(&pool->mutex);
    for (unsigned worker = 0; worker < worker_count; ++worker) {
        pool->jobs[worker] = (route_job){
            operation, context,
            route_count * worker / worker_count,
            route_count * (worker + 1) / worker_count,
            0,
            route_cpu_ids[worker]
        };
    }
    pool->completed = 0;
    ++pool->generation;
    pthread_cond_broadcast(&pool->work_ready);
    pthread_mutex_unlock(&pool->mutex);

    (void)run_route_job(&pool->jobs[0]);
    pthread_mutex_lock(&pool->mutex);
    while (pool->completed != worker_count - 1) {
        pthread_cond_wait(&pool->state_changed, &pool->mutex);
    }
    pthread_mutex_unlock(&pool->mutex);
    for (unsigned worker = 0; worker < worker_count; ++worker) {
        if (pool->jobs[worker].failed) fail("route operation failed");
    }
}

static void run_routes(size_t route_count, unsigned worker_count,
                       route_operation operation, void *context,
                       route_worker_pool *pool) {
    if (!route_count || !worker_count || worker_count > route_count ||
        worker_count > route_cpu_count) {
        fail("invalid route worker count");
    }
    if (pool) {
        run_routes_pool(route_count, worker_count, operation, context, pool);
        return;
    }
    if (worker_count == 1) {
        route_job job = {operation, context, 0, route_count, 0, route_cpu_ids[0]};
        (void)run_route_job(&job);
        if (job.failed) fail("route operation failed");
        return;
    }

    pthread_t *threads = allocate(worker_count - 1, sizeof(*threads));
    route_job *jobs = allocate(worker_count, sizeof(*jobs));
    for (unsigned worker = 0; worker < worker_count; ++worker) {
        jobs[worker] = (route_job){
            operation, context,
            route_count * worker / worker_count,
            route_count * (worker + 1) / worker_count,
            0,
            route_cpu_ids[worker]
        };
    }
    unsigned started = 0;
    for (unsigned worker = 1; worker < worker_count; ++worker) {
        const int status = pthread_create(&threads[worker - 1], NULL,
                                          run_route_job, &jobs[worker]);
        if (status != 0) {
            for (unsigned joined = 0; joined < started; ++joined) {
                (void)pthread_join(threads[joined], NULL);
            }
            free(jobs);
            free(threads);
            fail("could not create route worker thread");
        }
        ++started;
    }
    (void)run_route_job(&jobs[0]);
    for (unsigned worker = 0; worker < started; ++worker) {
        if (pthread_join(threads[worker], NULL) != 0) {
            free(jobs);
            free(threads);
            fail("could not join route worker thread");
        }
    }
    for (unsigned worker = 0; worker < worker_count; ++worker) {
        if (jobs[worker].failed) {
            free(jobs);
            free(threads);
            fail("route operation failed");
        }
    }
    free(jobs);
    free(threads);
}

static int project_gate_up_route(void *opaque, size_t route) {
    gate_up_context *context = opaque;
    const expert_weights *expert = find_expert(context->data,
                                                context->data->expert_ids[route]);
    const inkling_iq2_xxs_tensor_range view = {
        16, 2, {GATE_INPUT_WIDTH, GATE_OUTPUT_WIDTH}, IQ2_EXPERT_BYTES,
        0, GATE_OUTPUT_WIDTH, IQ2_EXPERT_BYTES, expert->iq2
    };
    const size_t token = route / TOP_K;
    const uint8_t *quantized = context->quantized_inputs + token * Q8_K_BYTES;
    return inkling_iq2_xxs_project_range_isa(&view, quantized,
        GATE_INPUT_WIDTH / 256,
        context->gate_output + route * GATE_OUTPUT_WIDTH, context->isa);
}

static int project_down_route(void *opaque, size_t route) {
    down_context *context = opaque;
    const expert_weights *expert = find_expert(context->data,
                                                context->data->expert_ids[route]);
    uint8_t q8_0[Q8_0_BYTES];
    if (inkling_iq4_nl_quantize_q8_0(
            context->situ_output + route * DOWN_INPUT_WIDTH,
            DOWN_INPUT_WIDTH, q8_0, sizeof(q8_0))) {
        return -1;
    }
    const inkling_iq4_nl_tensor_range view = {
        20, 2, {DOWN_INPUT_WIDTH, DOWN_OUTPUT_WIDTH}, IQ4_EXPERT_BYTES,
        0, DOWN_OUTPUT_WIDTH, IQ4_EXPERT_BYTES, expert->iq4
    };
    return inkling_iq4_nl_project_range_isa(&view, q8_0,
        DOWN_INPUT_WIDTH / 32,
        context->down_output + route * DOWN_OUTPUT_WIDTH, context->isa);
}

static sample run_once(const benchmark_data *data, float *gate_output,
                       float *situ_output, float *down_output,
                       float *weighted_output, float *moe_output,
                       uint8_t *q8_k, float *unit_weights,
                       inkling_iq2_xxs_isa iq2_isa,
                       inkling_iq4_nl_isa iq4_isa, unsigned worker_count,
                       route_worker_pool *pool) {
    sample result = {0};
    uint64_t start = monotonic_ns();
    for (uint32_t token = 0; token < TOKEN_COUNT; ++token) {
        const float *input = data->gate_input + token * GATE_INPUT_WIDTH;
        uint8_t *token_quantized = q8_k + token * Q8_K_BYTES;
        if (inkling_iq2_xxs_quantize_q8_k(input, GATE_INPUT_WIDTH,
                                          token_quantized, Q8_K_BYTES)) {
            fail("Q8_K activation pack failed");
        }
    }
    gate_up_context gate_context = {data, q8_k, gate_output, iq2_isa};
    run_routes(ROUTE_COUNT, worker_count, project_gate_up_route, &gate_context,
               pool);
    result.gate_up_ns = (double)(monotonic_ns() - start);

    start = monotonic_ns();
    if (inkling_situ_activate(gate_output, ROUTE_COUNT, GATE_WIDTH,
                              4.0f, 25.0f, situ_output)) {
        fail("SiTU activation failed");
    }
    result.situ_ns = (double)(monotonic_ns() - start);

    start = monotonic_ns();
    down_context down_context_value = {data, situ_output, down_output, iq4_isa};
    run_routes(ROUTE_COUNT, worker_count, project_down_route,
               &down_context_value, pool);
    result.down_ns = (double)(monotonic_ns() - start);

    start = monotonic_ns();
    for (size_t route = 0; route < ROUTE_COUNT; ++route) {
        for (size_t channel = 0; channel < DOWN_OUTPUT_WIDTH; ++channel) {
            weighted_output[route * DOWN_OUTPUT_WIDTH + channel] =
                down_output[route * DOWN_OUTPUT_WIDTH + channel] * data->route_weights[route];
        }
    }
    result.weighting_ns = (double)(monotonic_ns() - start);

    start = monotonic_ns();
    if (inkling_moe_weighted_aggregate(weighted_output, unit_weights,
            data->expert_ids, TOKEN_COUNT, TOP_K, EXPERT_COUNT,
            DOWN_OUTPUT_WIDTH, moe_output)) {
        fail("source-ordered route aggregation failed");
    }
    result.aggregate_ns = (double)(monotonic_ns() - start);
    result.total_ns = result.gate_up_ns + result.situ_ns + result.down_ns +
                      result.weighting_ns + result.aggregate_ns;
    result.cpu = sched_getcpu();
    return result;
}

static void usage(const char *name) {
    fprintf(stderr, "usage: %s BUNDLE WARMUPS REPEATS [iq2-isa [iq4-isa [workers [spawn|pool]]]]\n", name);
    exit(EXIT_FAILURE);
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 8) usage(argv[0]);
    const unsigned warmups = (unsigned)strtoul(argv[2], NULL, 10);
    const unsigned repeats = (unsigned)strtoul(argv[3], NULL, 10);
    if (!repeats || repeats > 1000 || warmups > 1000) usage(argv[0]);
    inkling_iq2_xxs_isa iq2_isa = INKLING_IQ2_XXS_ISA_AUTO;
    inkling_iq4_nl_isa iq4_isa = INKLING_IQ4_NL_ISA_SCALAR;
    unsigned worker_count = 1;
    int persistent_workers = 0;
    if (argc >= 5) {
        if (strcmp(argv[4], "scalar") == 0) iq2_isa = INKLING_IQ2_XXS_ISA_SCALAR;
        else if (strcmp(argv[4], "ssse3") == 0) iq2_isa = INKLING_IQ2_XXS_ISA_SSSE3;
        else if (strcmp(argv[4], "auto") != 0) usage(argv[0]);
    }
    if (argc >= 6) {
        if (strcmp(argv[5], "scalar") == 0) iq4_isa = INKLING_IQ4_NL_ISA_SCALAR;
        else if (strcmp(argv[5], "ssse3") == 0) iq4_isa = INKLING_IQ4_NL_ISA_SSSE3;
        else if (strcmp(argv[5], "auto") == 0) iq4_isa = INKLING_IQ4_NL_ISA_AUTO;
        else usage(argv[0]);
    }
    if (argc >= 7) {
        char *end = NULL;
        const unsigned long parsed = strtoul(argv[6], &end, 10);
        if (!argv[6][0] || !end || *end || parsed < 1 || parsed > ROUTE_COUNT) {
            usage(argv[0]);
        }
        worker_count = (unsigned)parsed;
    }
    if (argc == 8) {
        if (strcmp(argv[7], "pool") == 0) persistent_workers = 1;
        else if (strcmp(argv[7], "spawn") != 0) usage(argv[0]);
    }
    if (iq2_isa == INKLING_IQ2_XXS_ISA_SSSE3 &&
        !inkling_iq2_xxs_runtime_has_ssse3()) fail("SSSE3 requested on an unsupported CPU");
    if (iq4_isa == INKLING_IQ4_NL_ISA_SSSE3 &&
        !inkling_iq4_nl_runtime_has_ssse3()) fail("SSSE3 requested on an unsupported CPU");
    const char *selected_iq2_isa =
        iq2_isa == INKLING_IQ2_XXS_ISA_SCALAR ? "scalar" :
        iq2_isa == INKLING_IQ2_XXS_ISA_SSSE3 ? "ssse3" :
        inkling_iq2_xxs_runtime_has_ssse3() ? "ssse3" : "scalar";
    const char *selected_iq4_isa =
        iq4_isa == INKLING_IQ4_NL_ISA_SCALAR ? "scalar" :
        iq4_isa == INKLING_IQ4_NL_ISA_SSSE3 ? "ssse3" :
        inkling_iq4_nl_runtime_has_ssse3() ? "ssse3" : "scalar";
    cpu_set_t allowed_cpus;
    if (sched_getaffinity(0, sizeof(allowed_cpus), &allowed_cpus) != 0) {
        fail("could not read process CPU affinity");
    }
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &allowed_cpus)) route_cpu_ids[route_cpu_count++] = cpu;
    }
    if (worker_count > route_cpu_count) fail("worker count exceeds allowed CPU affinity");
    route_worker_pool *pool = persistent_workers
        ? route_pool_create(worker_count) : NULL;
    benchmark_data data = load_bundle(argv[1]);
    const size_t route_gate_values = ROUTE_COUNT * GATE_OUTPUT_WIDTH;
    const size_t route_down_values = ROUTE_COUNT * DOWN_OUTPUT_WIDTH;
    float *gate_output = allocate(route_gate_values, sizeof(float));
    float *situ_output = allocate(ROUTE_COUNT * GATE_WIDTH, sizeof(float));
    float *down_output = allocate(route_down_values, sizeof(float));
    float *weighted_output = allocate(route_down_values, sizeof(float));
    float *moe_output = allocate(TOKEN_COUNT * DOWN_OUTPUT_WIDTH, sizeof(float));
    uint8_t *q8_k = allocate(TOKEN_COUNT * Q8_K_BYTES, 1);
    float *unit_weights = allocate(ROUTE_COUNT, sizeof(float));
    for (size_t route = 0; route < ROUTE_COUNT; ++route) unit_weights[route] = 1.0f;

    for (unsigned i = 0; i < warmups; ++i) {
        (void)run_once(&data, gate_output, situ_output, down_output,
                       weighted_output, moe_output, q8_k, unit_weights,
                       iq2_isa, iq4_isa, worker_count, pool);
    }
    const uint64_t measured_wall_start = monotonic_ns();
    struct timespec process_start_time;
    struct timespec process_end_time;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &process_start_time) != 0) {
        fail("process clock start failed");
    }
    printf("iteration,cpu,gate_up_ns,situ_ns,down_ns,weighting_ns,aggregation_ns,total_ns\n");
    for (unsigned i = 0; i < repeats; ++i) {
        const sample measured = run_once(&data, gate_output, situ_output, down_output,
                                         weighted_output, moe_output, q8_k,
                                         unit_weights, iq2_isa, iq4_isa,
                                         worker_count, pool);
        printf("%u,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f\n", i, measured.cpu,
               measured.gate_up_ns, measured.situ_ns, measured.down_ns,
               measured.weighting_ns, measured.aggregate_ns, measured.total_ns);
    }
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &process_end_time) != 0) {
        fail("process clock end failed");
    }
    const uint64_t measured_wall_ns = monotonic_ns() - measured_wall_start;
    const uint64_t process_start_ns = (uint64_t)process_start_time.tv_sec * UINT64_C(1000000000) +
                                      (uint64_t)process_start_time.tv_nsec;
    const uint64_t process_end_ns = (uint64_t)process_end_time.tv_sec * UINT64_C(1000000000) +
                                    (uint64_t)process_end_time.tv_nsec;

    const double gate_error = max_abs_error(gate_output, data.expected_gate, route_gate_values);
    const double situ_error = max_abs_error(situ_output, data.expected_situ, ROUTE_COUNT * GATE_WIDTH);
    const double down_error = max_abs_error(down_output, data.expected_down, route_down_values);
    const double weighted_error = max_abs_error(weighted_output, data.expected_weighted, route_down_values);
    const double output_error = max_abs_error(moe_output, data.expected_output, TOKEN_COUNT * DOWN_OUTPUT_WIDTH);
    struct rusage usage_stats;
    if (getrusage(RUSAGE_SELF, &usage_stats) != 0) fail("getrusage failed");
    fprintf(stderr,
            "selected_isa iq2_xxs=%s iq4_nl=%s\n"
            "worker_mode=%s\n"
            "parity_max_abs gate_up=%.9g situ=%.9g down=%.9g weighted=%.9g output=%.9g\n"
            "peak_rss_kib=%ld repeats=%u warmups=%u routes_per_iteration=%u tokens_per_iteration=%u\n"
            "measured_process_cpu_ns=%llu measured_wall_ns=%llu worker_threads=%u\n",
            selected_iq2_isa, selected_iq4_isa,
            persistent_workers ? "pool" : "spawn",
            gate_error, situ_error, down_error, weighted_error, output_error,
            usage_stats.ru_maxrss, repeats, warmups, ROUTE_COUNT, TOKEN_COUNT,
            (unsigned long long)(process_end_ns - process_start_ns),
            (unsigned long long)measured_wall_ns, worker_count);
    if (gate_error > 1e-3 || situ_error > 1e-3 || down_error > 1e-3 ||
        weighted_error > 1e-3 || output_error > 1e-3) {
        fail("measured output differs from pinned P1.433 capture beyond 1e-3");
    }
    route_pool_destroy(pool);
    free(unit_weights);
    free(q8_k);
    free(moe_output);
    free(weighted_output);
    free(down_output);
    free(situ_output);
    free(gate_output);
    free_bundle(&data);
    return EXIT_SUCCESS;
}
