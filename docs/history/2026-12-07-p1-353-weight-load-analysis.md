# P1.353 — Performance-counter access and deterministic weight-load analysis

`perf stat` counters are unavailable in this session on either host. Local `perf_event_paranoid` is 3; T5500 is 4. Both deny CPU event access, and `perf stat -e cycles,instructions,cache-references,cache-misses -- taskset -c 0 sleep 0.1` exits 255 with the kernel permissions message. No sysctls or privileges were changed. Exact observations are in [perf-access evidence](evidence/2026-12-07-p1-353-perf-access.txt).

As the permitted fallback, [the deterministic source analyzer](../../scripts/analyze_inkling_bf16_weight_loads.py) verifies the single, batch4 and batch8 vector-loop structure and models the weight load operands from the row width, row count and group sizes. At width 2304, each output row issues 576 eight-byte weight-vector loads per matrix pass. The 384 rows make one pass 1,769,472 operand bytes, equal to the matrix size. The eight-token repeated-single path issues 14,155,776 bytes of weight-load operands; one batch8 pass issues 1,769,472 bytes, an 8× reduction in requested weight operands.

The model is explicitly not physical memory traffic. Cache residency, cache-line fills, prefetching, writebacks and contention change actual traffic. P1.352 shows this matrix fits L3 on both machines. Source-derived loop checks and per-count results are in [static load model evidence](evidence/2026-12-07-p1-353-static-weight-load-model.json).

**Boundary:** hardware counters remain blocked by kernel policy; no cache/DRAM byte claim is made. Next, P1.354 evaluates an AVX2 candidate for the Ryzen while retaining the baseline SSE2 path for X5675, gated by parity and per-host dispatch tests.
