# VIVERE research caveats for llm.asm

**Source:** VIVERE_AUDIT_REPORT_v2.md, audit snapshot dated 2026-11-29. This is a concise project-facing summary, not a replacement for the full audit.

- The primary multi-model extraction milestone is documented as achieved, with Qwen3.5-4B and Muse-Glimmer-30B runs over an 81-prompt corpus and separate hidden-state/card extraction.
- The audit distinguishes extraction from downstream deduplication, synthesis/reconciliation, independent verification, retrieval efficacy and model/student transfer. Those downstream capabilities were not demonstrated end to end in the audited snapshot; a narrow consolidation pilot exists.
- A hidden-state student-transfer experiment recorded a null result. The rank-128 artifact needed to independently reproduce it was not included in the audited archive.
- Representation reconstruction metrics, especially rank-8 explained variance on a synthetic corpus, do not prove factual recall or semantic knowledge retention.
- Textual claim extraction and hidden-state/card extraction are distinct data products and require distinct evaluation metrics.
- Model agreement and model-reported confidence are not truth verification. Preserve extracted, normalized, corroborated, contested, verified, retracted and superseded as distinguishable states.
- Each artifact needs source/model revision, tokenizer, prompt/pipeline, extraction code, dataset hash, output hash, timestamp, license and provenance.
- Do not ingest raw user conversations, secrets, private repository data or unlicensed sources by default.

**Impact on llm.asm:** VIVERE can produce provenance-rich claims and training signals. It must not be treated as an already-validated factual database, a direct Engram row generator or a source of interchangeable hidden-state tensors. Use it as an optional offline producer, validate each export, and retain independent held-out downstream evaluations.
