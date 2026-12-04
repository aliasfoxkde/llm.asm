# P1.9 — Versioned tensor metadata implementation

- **Date:** 2026-12-04
- **Task ID:** P1.9 (completed; see closure update below)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `402f2ab`
- **End commit:** see containing progress commit
- **Agent/runtime:** Codex; exact model/runtime version unknown
- **Skills used:** repository `task-execution`, `docs-maintenance`; benchmarking guidance referenced for deterministic evidence expectations.
- **Tools:** `rg`, `sed`, `apply_patch`, `make`, NASM, Python 3, Git
- **Scope:** define and validate a standalone versioned tensor descriptor table; exporter/container and assembly loader integration remain outstanding
- **Evidence class:** test-verified codec behavior

## Initial codec substep

Added `scripts/asmbin_metadata.py` with a versioned, fixed-width descriptor table. Descriptors encode tensor identity and layer, storage dtype/layout, rank and dimensions, absolute byte offset, and byte length. It recognizes F32, split-row Q8 with FP16/FP32 scales, and GGML Q4_0 blocks. Shape/layout length checks reject incompatible rows. Decoder checks header/version/entry sizes, exact table length, identities, duplicate descriptors, in-file ranges, and overlapping tensor ranges.

Added opt-in `--tensor-metadata` export support in `scripts/export_weights.py`. It writes v3 with a 32-byte extension at header offset 128 and the versioned table appended after tensors. v1/v2 output remains the default. Each Q8/F32 payload is described explicitly, including layer-local projection and norm tensors. Added a tiny deterministic safetensors/tokenizer fixture test that exports v1, v2 and v3, verifies legacy version defaults, then decodes and checks v3 descriptor count, byte ranges and layouts. The empty-merge tokenizer case is now handled, and EOS/tokenizer files are opened with context managers.

Added `scripts/test_asmbin_metadata.py` with five tests for descriptor round-trip and malformed header, table size, storage length, file range, duplicate identity, and overlap rejection; `scripts/test_asmbin_export_metadata.py` covers versioned export and Python-side metadata round-trip.

## Validation

- `python3 scripts/test_asmbin_metadata.py` — 5 tests passed; output is in [codec test evidence](evidence/2026-12-04-p1-9-metadata-codec-tests.txt).
- `python3 scripts/test_asmbin_export_metadata.py` — 1 test passed; output is in [export evidence](evidence/2026-12-04-p1-9-metadata-export-tests.txt).
- `python3 scripts/test_q4_0_ref.py` — 5 P1.8 regression tests passed.
- `python3 -m py_compile scripts/export_weights.py scripts/asmbin_metadata.py scripts/test_asmbin_export_metadata.py` — passed.
- `git diff --check` — passed.

## Limitations and next subtask

This initial substep did not yet integrate the exporter or runtime. The following append-only closure update supersedes that interim status.

## Closure update — exporter, runtime validation and compatibility

Added v3 exporter support and Q4_0 per-tensor export selection (`--tensor-metadata --q4-tensors <ids>`). Default export remains v1/v2. The v3 extension points to a 16-byte table header and 40-byte descriptors. `shared/transformer.asm` validates canonical tensor identity/order, dimensions, F32/Q8 dtype and layout, payload lengths, exact existing Q8 payload offsets, descriptor range ordering and table bounds. It rejects Q4_0 files before inference because no Q4_0 inference kernel exists yet.

The tiny synthetic exporter test covers tied/QK-norm and untied/no-QK-norm models; exports and verifies v1, v2, v3 FP16-scale, v3 FP32-scale and selected-Q4_0 files. The independent Python model reader round-trips v3 Q8 weights. With the assembled binary, v1/v2 and both v3 Q8 files run one-token inference; the untied/no-QK-norm v3 fixture also runs. Seven mutated v3 descriptor/header cases reject with status 2 and an `invalid .asmbin` message. The Q4_0 fixture's metadata round-trips and the runtime rejects the file.

### Final validation

- `make clean && make inference` — clean NASM/LD build passed.
- `ASM_BIN=build/asm-llm python3 scripts/test_asmbin_export_metadata.py` — passed, including legacy and v3 runtime loads, Q4_0 rejection, and seven malformed-container cases. Output: [export/runtime tests](evidence/2026-12-04-p1-9-metadata-export-tests.txt).
- `python3 scripts/test_asmbin_metadata.py` — 5 tests passed; see [codec tests](evidence/2026-12-04-p1-9-metadata-codec-tests.txt).
- `python3 scripts/test_q4_0_ref.py` — 5 P1.8 fixed-vector tests passed; deterministic quality metrics are retained in [P1.8 evidence](evidence/2026-12-04-p1-8-q4-0-reference-tests.txt).
- `make test-math && python3 scripts/test_math.py build/test_math` — pure assembly math and Q8 SIMD tests passed; see [math regression](evidence/2026-12-04-p1-9-math-regression.txt).
- `make test-cpu-features test-cpu-gate` — mocked CPUID/XCR0 and startup gate tests passed (9 cases each); supported CLI checks passed.
- `python3 -m py_compile scripts/export_weights.py scripts/asmbin_metadata.py scripts/q4_0_ref.py scripts/verify_ref.py scripts/test_asmbin_metadata.py scripts/test_asmbin_export_metadata.py` and `git diff --check` — passed.
- A generic `make test` target does not exist; tests were run through the repository's concrete Make targets and Python harnesses.

Test runtime environment: Debian 13 x86_64 container, Python 3.13.5, NASM 2.16.03; live CPUID identified `AuthenticAMD`, family 23/model 104, with usable AVX2/FMA/F16C. This is the current tool host, not either named target system. No target hardware benchmark was run for P1.9.

P1.9 acceptance is met: old v1/v2 runtime compatibility, new v3 round-trip, and malformed descriptor rejection are covered. Q4_0 storage is explicit and testable but remains unsupported for inference. P1.5 remains blocked on a safe X5675-compatible Q8 backend; do not run X5675 inference. Next atomic task: P1.10, implement and validate the AVX2 Q4_0 kernel on the supported i5 path.
