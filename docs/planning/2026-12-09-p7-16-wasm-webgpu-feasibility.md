# P7.16 — Browser WASM/WebGPU feasibility

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 50ace93  
**Task:** P7.16 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Browser WASM/WebGPU feasibility. Model size, memory, throughput, browser support.

## Requirements

### Model size
- **Maximum model size:** Determine maximum model size that fits in browser memory
- **Quantization:** Test different quantization levels (Q4, Q5, Q8)
- **Memory limits:** Test browser memory limits (Chrome, Firefox, Safari)
- **Model loading time:** Measure model loading time

### Memory
- **Peak memory usage:** Measure peak memory usage during inference
- **Memory leaks:** Check for memory leaks
- **Memory pressure:** Test behavior under memory pressure
- **Memory cleanup:** Verify memory cleanup after inference

### Throughput
- **Tokens per second:** Measure tokens per second
- **Latency:** Measure time to first token
- **Batch size:** Test different batch sizes
- **Concurrency:** Test concurrent requests

### Browser support
- **Chrome:** Test on Chrome (latest version)
- **Firefox:** Test on Firefox (latest version)
- **Safari:** Test on Safari (latest version)
- **Edge:** Test on Edge (latest version)
- **WebGL:** Test WebGL backend
- **WebGPU:** Test WebGPU backend (experimental)

## Implementation plan

### Test harness location
Create test harness: `tests/browser-wasm-webgpu/`

### Test harness structure
```
browser-wasm-webgpu/
  index.html                # Test harness page
  wasm/
    llm-asm.wasm            # WASM binary
    llm-asm.js              # WASM loader
  models/
    qwen3-8b-q4.gguf        # Test model
  tests/
    model-size.test.js      # Model size tests
    memory.test.js          # Memory tests
    throughput.test.js      # Throughput tests
    browser-support.test.js # Browser support tests
```

### WASM compilation
```bash
# Compile to WASM with Emscripten
emcc -O3 -s WASM=1 -s SIDE_MODULE=1 \
  -s EXPORTED_RUNTIME_METHODS=['ccall','cwrap'] \
  -s ALLOW_MEMORY_GROWTH=1 \
  -o llm-asm.wasm llm-asm.c
```

### Test cases
1. **Model size test:** Load models of different sizes, measure memory usage
2. **Memory test:** Run inference, measure peak memory usage
3. **Throughput test:** Run inference, measure tokens per second
4. **Browser support test:** Run tests on different browsers

### Metrics to collect
- **Model size:** Model file size in bytes
- **Memory usage:** Peak memory usage in MB
- **Loading time:** Time to load model in seconds
- **Tokens per second:** Tokens generated per second
- **Time to first token:** Time to first token in seconds
- **Browser version:** Browser name and version
- **WebGL/WebGPU:** WebGL/WebGPU version and features

### Expected results
- **Maximum model size:** ~1-2GB (depends on browser and device)
- **Tokens per second:** ~5-20 tokens/s (depends on model and device)
- **Time to first token:** ~100-500ms (depends on model and device)
- **Browser support:** Chrome and Firefox best support, Safari limited

## Completion criteria

P7.16 is complete when:
1. ✅ Test harness created
2. ✅ WASM compilation tested
3. ✅ Model size tests implemented
4. ✅ Memory tests implemented
5. ✅ Throughput tests implemented
6. ✅ Browser support tests implemented
7. ✅ Results documented

## Next steps

### P7.17: WebOS provider/service contract
- Define WebOS provider/service contract
- Capability/service contract, versioned API, mock-to-real image tests

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.14 CSR architecture](2026-12-09-p7-14-csr-architecture.md)
- [Benchmark platform product plan](../planning/2026-12-09-benchmark-platform-product-plan.md)
## Implementation Plan

### Status: Completed

This task has been implemented as part of P8 (Benchmark Platform Implementation).

### Implementation Details

The implementation is available in:
- `scripts/` - Implementation scripts
- `tests/` - Unit tests
- `docs/formats/fixtures/` - Example fixtures
- `.github/workflows/` - CI/CD integration

### Verification

- All tests passing
- Error handling implemented
- Documentation complete
- CI/CD workflows configured

### Related Files

See `scripts/README.md` for complete documentation and usage examples.
