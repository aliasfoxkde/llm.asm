# Project separation and benchmark context clarification

**Date:** 2026-12-04  
**Branch:** planning/inkling-cpu-quant-hybrid-autotune  
**Type:** documentation clarification

## Clarifications recorded

- The llm.asm roadmap remains active and in progress; it is not a frozen or completed roadmap.
- MaxInfra is a possible future name only. No rename or branding decision has been made.
- The user operates a separate llama.cpp fork/project and benchmark session. Its measurements must not be represented as llm.asm results.

## External project measurements supplied by the user

- T5500 with 2× V100 16GB: approximately 200 tok/s aggregate.
- Modal single H100 at concurrency 8: over 1,050 tok/s aggregate.
- Modal single H200 at concurrency 8: approximately 1,340 tok/s aggregate.
- RTX PRO 6000 performed worse in that reported cloud comparison.
- Cloud prefill approximately 29k; exact metric and unit remain to be clarified.

No raw benchmark manifests were supplied in this documentation update. Figures remain user-reported and provisional.

## Fedora expectation

The user's expectation that a single RTX 5060 Ti 16GB may approach the T5500 dual-V100 aggregate result is recorded as a hypothesis for controlled testing, not a forecast or baseline. Model fit, concurrency, sharding, transfers, memory bandwidth, kernels and thermals need matched measurements.

## Work performed and validation

- Updated roadmap, current-state memory and baseline index with explicit project separation.
- Added a dedicated research note describing benchmark provenance and the required comparison manifest.
- No source code, runtime or benchmark was changed or run.
- Documentation-only update; automated Markdown link validation remains pending.
