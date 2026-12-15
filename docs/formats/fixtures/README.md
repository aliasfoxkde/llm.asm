# Benchmark Manifest Fixtures

This directory contains example benchmark manifests for testing and demonstration.

## Fixture Files

- `manifest-submitted.json` - Example with trust label "submitted"
- `manifest-protocol-valid.json` - Example with trust label "protocol-valid"
- `manifest-reproduced.json` - Example with trust label "reproduced"

## Usage

These fixtures can be used for:

1. **Testing** - Validate that tools process manifests correctly
2. **Demonstration** - Show example output format
3. **Development** - Test new features without running actual benchmarks

## Format

All fixtures conform to the schema in `../public-benchmark-run-v1.schema.json`.

## Trust Labels

- **submitted** - Initial submission, not yet validated
- **protocol-valid** - Passed protocol validation
- **reproduced** - Successfully reproduced by another party
- **attested** - Officially attested by the project

## Validation

To validate a fixture:

```bash
python scripts/validate_benchmark_manifest.py docs/formats/fixtures/manifest-submitted.json
```

## Dataset Generation

To generate a dataset from these fixtures:

```bash
python scripts/generate_benchmark_dataset.py docs/formats/fixtures/ site/benchmarks/data/
```
