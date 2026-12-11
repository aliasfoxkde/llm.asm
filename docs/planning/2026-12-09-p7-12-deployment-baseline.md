# P7.12 — Matched deployment-mode baseline

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** ee1ebff  
**Task:** P7.12 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Match native tuned/portable/container/VM. Same host/model/workload; repeated A/B, raw traces.

## Requirements

### Deployment modes to match
1. **Native tuned:** Target-tuned build (AVX2, FMA, etc.)
2. **Native portable:** Portable build (SSE4.2, no AVX)
3. **Container:** Docker/Podman container
4. **VM:** Virtual machine (QEMU, VirtualBox, etc.)

### Same host
- **Identical hardware:** Same CPU, GPU, memory, storage
- **Identical OS:** Same OS version, kernel version
- **Identical drivers:** Same driver versions
- **Identical environment:** Same environment variables, config

### Same model
- **Identical model file:** Same model hash
- **Identical quantization:** Same quantization format
- **Identical tokenizer:** Same tokenizer hash
- **Identical chat template:** Same chat template hash

### Same workload
- **Identical prompt:** Same input tokens
- **Identical output length:** Same requested output tokens
- **Identical sampling:** Same temperature, top_p, top_k, seed
- **Identical concurrency:** Same concurrency level

### Repeated A/B
- **Multiple runs:** Minimum 3 runs per deployment mode
- **Randomized order:** Randomize run order to avoid bias
- **Same conditions:** Same thermal state, same background load
- **Raw traces:** Capture raw timing data for each run

## Implementation plan

### Baseline script location
Create script: `scripts/benchmark_deployment_baseline.py`

### Baseline interface
```python
def run_deployment_baseline(
    host: str,
    model_path: Path,
    workload: dict,
    deployment_modes: list[str],
    runs_per_mode: int = 3,
    output_dir: Path
) -> dict:
    """Run matched deployment-mode baseline."""
```

### Deployment mode configurations
```python
DEPLOYMENT_CONFIGS = {
    "native_tuned": {
        "build_flags": "-march=native -mavx2 -mfma",
        "backend": "cpu_simd",
        "build_profile": "native_tuned"
    },
    "native_portable": {
        "build_flags": "-march=x86-64 -msse4.2",
        "backend": "cpu_simd",
        "build_profile": "native_portable"
    },
    "container": {
        "container_image": "llm-asm:latest",
        "backend": "cpu_simd",
        "build_profile": "container"
    },
    "vm": {
        "vm_image": "ubuntu-24.04.qcow2",
        "backend": "cpu_simd",
        "build_profile": "native_portable"
    }
}
```

### Output format
```json
{
  "baseline_id": "deployment-baseline-001",
  "host": "fedora-i5-13600k",
  "model": "qwen3-8b-q8",
  "workload": {
    "input_tokens": 128,
    "requested_output_tokens": 128,
    "concurrency": 1
  },
  "deployment_modes": [
    {
      "mode": "native_tuned",
      "runs": [
        {
          "run_id": "abc123...",
          "measurements": [...],
          "raw_trace": "..."
        }
      ]
    }
  ]
}
```

### Analysis
- **Compare deployment modes:** Compare performance across modes
- **Identify bottlenecks:** Identify performance bottlenecks
- **Generate report:** Generate comparison report
- **Visualize results:** Generate charts and graphs

## Completion criteria

P7.12 is complete when:
1. ✅ Baseline script created
2. ✅ Deployment mode configurations defined
3. ✅ Same host/model/workload verified
4. ✅ Repeated A/B runs implemented
5. ✅ Raw traces captured
6. ✅ Analysis and reporting implemented

## Next steps

### P7.13: Product/marketing site
- Build product/marketing site
- Brand, true support labels, docs/downloads, evidence-backed claims

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.1 benchmark suite definitions](2026-12-09-p7-1-benchmark-suites.md)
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
