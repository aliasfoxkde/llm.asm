# P0-05: Inventory tests, regression fixtures and benchmark scripts

**Completed:** 2026-12-21
**Task:** P0-05 from Phase P0 (Source, hardware, model and baseline inventory)
**Prerequisite:** P0-01

## Objective

Inventory tests, regression fixtures and benchmark scripts to create a test map and baseline command list.

## Test inventory

### Python tests

**Directory:** `tests/`
**Test files:**
- `test_api_endpoints.py`: API endpoint tests
- `test_basic.py`: Basic functionality tests
- `test_benchmark_deployment_baseline.py`: Benchmark deployment baseline tests
- `test_bounded_search.py`: Bounded search tests
- `test_browser_wasm_harness.py`: Browser WASM harness tests
- `test_capability_filter.py`: Capability filter tests
- `test_csr_shell.py`: CSR shell tests
- `test_emit_benchmark_manifest.py`: Benchmark manifest emission tests
- `test_error_handling.py`: Error handling tests
- `test_generate_benchmark_dataset.py`: Benchmark dataset generation tests
- `test_generate_benchmark_explorer.py`: Benchmark explorer generation tests
- `test_generate_marketing_site.py`: Marketing site generation tests
- `test_generate_runtime_dashboard.py`: Runtime dashboard generation tests
- `test_integration.py`: Integration tests
- `test_inventory_make_targets.py`: Make target inventory tests
- `test_pair_local_service.py`: Pair local service tests

**Test fixtures:**
- `golden.json`: Golden reference data

### Assembly tests

**Directory:** `01-qwen3-inference/`
**Test files:**
- `test_cpu_features.asm`: CPU feature detection tests
- `test_cpu_gate.asm`: CPU gate tests
- `test_cpu_reject.asm`: CPU rejection tests
- `test_cpu_safe_gate.asm`: CPU safe gate tests
- `test_expert_device_promotion.c`: Expert device promotion tests
- `test_expert_host_promotion_cuda.c`: Expert host promotion CUDA tests
- `test_expert_host_staging.c`: Expert host staging tests
- `test_expert_residency.c`: Expert residency tests
- `test_hot_row_cache.c`: Hot row cache tests
- `test_inkling_conv.c`: Inkling convolution tests
- `test_inkling_iq4_nl_dispatch.c`: Inkling IQ4_NL dispatch tests
- `test_inkling_layer2_qkv_projection.c`: Inkling layer2 QKV projection tests

### Benchmark scripts

**Directory:** `scripts/`
**Benchmark scripts:**
- `bench_cpu_baseline.py`: CPU baseline benchmark
- `bench_iq4_xs_matmul.c`: IQ4_XS matrix multiplication benchmark

## Baseline command list

### Test commands

```bash
# Run all Python tests
pytest tests/

# Run specific test file
pytest tests/test_basic.py

# Run assembly tests (requires build)
make test
```

### Benchmark commands

```bash
# Run CPU baseline benchmark
python scripts/bench_cpu_baseline.py

# Run IQ4_XS matrix multiplication benchmark
# (requires compilation)
gcc -o bench_iq4_xs_matmul scripts/bench_iq4_xs_matmul.c -lm
./bench_iq4_xs_matmul
```

## Test coverage

### Covered areas

- API endpoints
- Basic functionality
- Benchmark deployment
- Bounded search
- Browser WASM harness
- Capability filter
- CSR shell
- Benchmark manifest emission
- Error handling
- Benchmark dataset generation
- Benchmark explorer generation
- Marketing site generation
- Runtime dashboard generation
- Integration
- Make target inventory
- Pair local service
- CPU features
- CPU gate
- CPU rejection
- CPU safe gate
- Expert device promotion
- Expert host promotion (CUDA)
- Expert host staging
- Expert residency
- Hot row cache
- Inkling convolution
- Inkling IQ4_NL dispatch
- Inkling layer2 QKV projection

### Missing coverage

**Not covered:**
- GPU kernel tests (PTX kernels)
- Quantization kernel tests (IQ1_S, IQ2_S, etc.)
- Model loader tests
- KV cache tests
- Sampler tests
- Server tests
- CLI tests

## Evidence

- Python tests: `tests/` (16 test files)
- Assembly tests: `01-qwen3-inference/` (12 test files)
- Benchmark scripts: `scripts/` (2 benchmark scripts)
- Test fixtures: `tests/golden.json`

## Limitations

- **No test execution:** This task inventories tests, not test execution results
- **No coverage metrics:** This task inventories tests, not coverage metrics
- **No performance baselines:** This task inventories tests, not performance baselines

## Next task

P0-06: Reproduce existing Ternary-Bonsai GPU baseline (requires P0-05)
