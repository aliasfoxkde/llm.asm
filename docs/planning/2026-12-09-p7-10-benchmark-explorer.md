# P7.10 — Static benchmark explorer

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 7255057  
**Task:** P7.10 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Build static benchmark explorer. Filters, cohorts, sample counts, distributions, run pages, downloadable data.

## Requirements

### Filters
- **Model/artifact:** Filter by model ID, revision, quantization
- **Hardware:** Filter by CPU vendor, GPU vendor, memory
- **Backend:** Filter by execution backend (cpu_simd, cuda_ptx, webgpu, etc.)
- **Deployment:** Filter by deployment mode (native_host, container, browser_webgpu, etc.)
- **Workload:** Filter by input tokens, output tokens, concurrency
- **Context:** Filter by context length
- **Trust label:** Filter by trust label (submitted, protocol-valid, reproduced, attested)

### Cohorts
- **Cohort definition:** Group records by comparable dimensions
- **Cohort visibility:** Show cohort definition and sample count
- **Cohort separation:** Never mix incompatible cohorts
- **Cohort statistics:** Show median, spread, sample count per cohort

### Sample counts
- **Per-run samples:** Show number of measurements per run
- **Per-cohort samples:** Show number of runs per cohort
- **Low-sample warning:** Mark cohorts with < 3 samples as provisional
- **Aggregate policy:** Aggregate repeats within device first

### Distributions
- **Per-run distributions:** Show distribution of measurements (histogram, box plot)
- **Per-cohort distributions:** Show distribution across runs in cohort
- **Percentiles:** Show p50, p90, p95, p99
- **Spread:** Show IQR, MAD, or std dev

### Run pages
- **Run details:** Show full manifest for each run
- **Raw trace:** Link to raw trace data
- **Reproduction steps:** Show how to reproduce
- **Trust labels:** Show trust labels and timestamps
- **Validation status:** Show validation results

### Downloadable data
- **Dataset download:** Download full dataset as JSON
- **Filtered download:** Download filtered subset
- **Individual run download:** Download individual run manifest
- **Raw trace download:** Download raw trace data

## Implementation plan

### Explorer location
Create static site: `site/benchmarks/`

### Explorer structure
```
site/benchmarks/
  index.html                # Main explorer page
  models/
    <model-slug>/
      index.html            # Model-specific page
  hardware/
    <hardware-slug>/
      index.html            # Hardware-specific page
  runs/
    <run-id>/
      index.html            # Run detail page
  data/
    dataset.json            # Full dataset
    index.json              # Dataset index
```

### Technology stack
- **Static site generator:** Hugo, Jekyll, or custom Python script
- **JavaScript:** Vanilla JS or lightweight framework (Alpine.js, htmx)
- **Charts:** Chart.js, Plot.js, or custom SVG
- **Styling:** Tailwind CSS or custom CSS

### Data loading
- **Static JSON:** Load dataset.json on page load
- **Client-side filtering:** Filter in JavaScript
- **Pagination:** Paginate large datasets
- **Lazy loading:** Load run details on demand

### Routes
- `/benchmarks/` - Main explorer
- `/benchmarks/models/<slug>/` - Model-specific page
- `/benchmarks/hardware/<slug>/` - Hardware-specific page
- `/benchmarks/runs/<run-id>/` - Run detail page

## Completion criteria

P7.10 is complete when:
1. ✅ Explorer structure defined
2. ✅ Filters implemented
3. ✅ Cohorts implemented
4. ✅ Sample counts displayed
5. ✅ Distributions displayed
6. ✅ Run pages implemented
7. ✅ Downloadable data implemented

## Next steps

### P7.11: Agent trace suite
- Define agent trace suite
- Licensed fixtures, deterministic fake tools, safe replay

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.9 dataset generator](2026-12-09-p7-9-dataset-generator.md)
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
