# P1.19 — validate pinned Inkling loop controller/query tensors

- **Date:** 2026-12-04
- **Task IDs:** P1.19 complete; controller tensor payloads and project inference remain unimplemented
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `e5abbbd`
- **End commit:** `c3ed4e1` (raw metadata fields, loop tensor validator, evidence and tests)
- **Skills:** repository `task-execution` and `docs-maintenance`
- **Tools:** Python 3.13, standard-library GGUF parser, pinned llama.cpp metadata TSV, `unittest`, `py_compile`, Git
- **Scope:** verify the pinned IQ3_S header tensor descriptors for Inkling loop query/controller weights; no tensor payload or inference execution.

## Result

The raw GGUF reader now preserves the small `inkling2_loop.*` metadata fields needed for architecture checks while continuing to skip tokenizer arrays and tensor payloads. Its extended IQ3_S inventory still matches the pinned generic C API dump across all 704 tensors.

Added [a fail-closed controller tensor validator](../../scripts/check_inkling_loop_tensors.py). It compares GGUF metadata to the pinned model config, verifies a fixed loop `[6,18)` with 3 passes, 24 physical layers and hidden width 2,304, and reads gate rank 64 from the official GGUF. It validates exactly 156 F32 descriptors across core layers 6–17: one `loop_msg_query` tensor and the q/k/v/ffn down, gain and forget matrices per layer. Shapes match pinned llama.cpp: query `[2304,4]`, down `[4608,64]`, gain/forget `[64,2304]`.

An initial extended-reader run retained Inkling metadata during parsing but returned only general architecture metadata. The return schema was corrected, and the regenerated inventory now includes 37 selected metadata fields. No model weight payloads were loaded.

## Validation

- Four validator tests pass: valid contract, missing tensor rejection, wrong shape/type rejection, and extra loop tensor rejection.
- Two raw reader tests pass, including metadata retention for gate rank 64 and fail-closed unknown quant type behavior.
- The actual IQ3_S inventory validates all 156 controller/query tensors and independently cross-checks all 704 tensor records against the generic C API dump.
- `py_compile` passes for the parser, validator and tests. No GPU calls or inference were made.

Evidence: [machine-readable validation manifest](evidence/2026-12-04-p1-19-inkling-loop-tensor-contract.json), [extended IQ3_S metadata/tensor inventory](evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json), [P0.13a C API inventory](evidence/2026-12-04-t5500-inkling-iq3s-c-api.tsv), [pinned model manifest](evidence/2026-12-04-inkling-model-manifest.json), [validator](../../scripts/check_inkling_loop_tensors.py), and [validator tests](../../scripts/test_check_inkling_loop_tensors.py).

## Limits and next task

This validates tensor names, metadata shapes, type IDs and core-layer coverage only. It does not decode F32 controller payloads, compare real controller values, prove `llm.asm` support or establish model quality. P0.7 V100 safety, P0.10 RTX occupancy and P0.11 Inkling runtime/quality gates remain unchanged.

**Next atomic task:** P1.20 — build a per-type compatibility matrix for the pinned IQ3_S tensor inventory against `.asmbin` v3's implemented F32/Q8_0/Q4_0 formats and the current exporter/loader. Identify what can be represented directly and what requires conversion or a new decoder before runtime work begins.
