# Benchmark Platform Scripts

This directory contains scripts for the benchmark platform implementation (P8).

## Overview

The benchmark platform provides tools for:
- Emitting schema-compliant benchmark manifests
- Validating manifests against the schema
- Sanitizing manifests for privacy-safe export
- Generating deterministic datasets from accepted records
- Running matched deployment-mode baselines
- Orchestrating end-to-end workflows

## Scripts

### emit_benchmark_manifest.py

Emits schema-compliant benchmark manifests from benchmark results.

**Usage:**
```bash
python3 scripts/emit_benchmark_manifest.py <input.json>
```

**Input format:**
```json
{
  "run_id": "optional-64-char-hex",
  "protocol": {...},
  "suite": {...},
  "runtime": {...},
  "model": {...},
  "deployment": {...},
  "hardware": {...},
  "workload": {...},
  "measurements": [...],
  "quality": {...},
  "reliability": {...},
  "status": "completed",
  "validation": {...},
  "output_path": "manifest.json"
}
```

**Output:** Schema-compliant manifest file

### validate_benchmark_manifest.py

Validates benchmark manifests against the schema.

**Usage:**
```bash
python3 scripts/validate_benchmark_manifest.py <manifest.json>
```

**Validation checks:**
- Required fields present
- Schema version correct
- Run ID format (64-char hex)
- Hash format (SHA256)
- Numeric ranges
- Measurement values

**Exit codes:**
- 0: Validation passed
- 1: Validation failed
- 2: Error (file not found, invalid JSON, etc.)

### sanitize_benchmark_export.py

Sanitizes manifests for privacy-safe export using allowlist and redaction.

**Usage:**
```bash
python3 scripts/sanitize_benchmark_export.py <input.json> [output.json]
```

**Features:**
- Allowlist-based field export
- Redaction of sensitive fields (prompt, response, paths, network, user)
- Preview of what will be exported

**Default allowlist:** Safe fields like schema_version, run_id, protocol.id, suite.id, runtime.name, model.id, deployment.mode, hardware specs, workload parameters, measurements, quality.gate_result, status

### generate_benchmark_dataset.py

Generates deterministic datasets from accepted benchmark records.

**Usage:**
```bash
python3 scripts/generate_benchmark_dataset.py <input_dir> <output_dir> [version]
```

**Features:**
- Trust label filtering (submitted, protocol-valid, reproduced, attested)
- Duplicate detection by run_id
- Deterministic output (sorted by run_id)
- Provenance tracking

**Output files:**
- `dataset.json` - Complete dataset
- `index.json` - Index with run IDs
- `provenance.json` - Provenance information

### benchmark_deployment_baseline.py

Runs matched deployment-mode baselines for performance comparison.

**Usage:**
```bash
python3 scripts/benchmark_deployment_baseline.py <host> <model_path> <output_dir> [modes...]
```

**Deployment modes:**
- `native_tuned` - Native build with CPU-specific optimizations
- `native_portable` - Portable native build
- `container` - Containerized deployment
- `vm` - Virtual machine deployment

**Output:** Baseline comparison file with repeated runs per mode

### run_benchmark_workflow.py

Orchestrates the complete benchmark workflow end-to-end.

**Usage:**
```bash
python3 scripts/run_benchmark_workflow.py <input.json> <output_dir> <dataset_dir>
```

**Workflow steps:**
1. Emit manifest from input
2. Validate manifest
3. Sanitize for export
4. Generate dataset

## Testing

Run tests for all scripts:

```bash
python3 -m pytest tests/test_emit_benchmark_manifest.py tests/test_sanitize_benchmark_export.py tests/test_validate_benchmark_manifest.py -v
```

## Fixtures

Example manifests are available in `docs/formats/fixtures/`:
- `manifest-submitted.json` - Trust label: submitted
- `manifest-protocol-valid.json` - Trust label: protocol-valid
- `manifest-reproduced.json` - Trust label: reproduced

## Schema

All manifests conform to the schema in `docs/formats/public-benchmark-run-v1.schema.json`.

## Error Handling

All scripts include comprehensive error handling:
- File not found errors
- Invalid JSON errors
- Permission denied errors
- Missing required field errors
- Validation errors

Exit codes:
- 0: Success
- 1: Usage error or validation failure
- 2: Runtime error (file not found, permission denied, etc.)

## Examples

### Complete workflow example

```bash
# Run complete workflow
python3 scripts/run_benchmark_workflow.py \
  docs/formats/fixtures/manifest-submitted.json \
  /tmp/output \
  /tmp/dataset
```

### Individual script examples

```bash
# Emit manifest
python3 scripts/emit_benchmark_manifest.py input.json

# Validate manifest
python3 scripts/validate_benchmark_manifest.py manifest.json

# Sanitize for export
python3 scripts/sanitize_benchmark_export.py manifest.json sanitized.json

# Generate dataset
python3 scripts/generate_benchmark_dataset.py docs/formats/fixtures/ site/benchmarks/data/

# Run deployment baseline
python3 scripts/benchmark_deployment_baseline.py \
  myhost \
  /path/to/model.gguf \
  /tmp/baseline \
  native_tuned native_portable
```

## Dependencies

- Python 3.8+
- No external dependencies (uses standard library only)

## Related Documentation

- [Benchmark Protocol](../docs/benchmarks/README.md)
- [Public Run Format](../docs/formats/public-benchmark-run-v1.md)
- [Schema](../docs/formats/public-benchmark-run-v1.schema.json)
- [Fixtures](../docs/formats/fixtures/README.md)
