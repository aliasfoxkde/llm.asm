# P1.127 current-head Fedora Qwen3 quality screen

- **Date:** 2026-12-05
- **Source:** clean code commit `e2b266ccfe551657a450a3e635b273d325996047` on `planning/inkling-cpu-quant-hybrid-autotune`; current CPU binary SHA256 `49558d3bedd3b2bdaf58c6f757b7f0a6c789ff16bf0d46d3d61eadb16f5e2867`.
- **Model/tokenizer:** pinned Qwen3-0.6B Q8_0 `.asmbin` SHA256 `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`; tokenizer SHA256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`.
- **Dataset:** Salesforce/WikiText revision `b08601e04326c79dfdd32d625aee71d232d685c3`, raw-v1 test parquet SHA256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`. Reconstructed UTF-8 text is 1,287,656 bytes, SHA256 `bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a`; tokenizer produced 298,938 tokens.
- **Protocol:** `scripts/ppl_eval.py`, context 512, first four chunks, 255 scored tokens per chunk, two threads, CPU only.
- **Result:** PPL `18.7969 ± 2.0518` over 1,020 scored tokens, 188 seconds. Per-chunk cumulative PPL was 12.2721, 17.6469, 17.7509, 18.7969.
- **Interpretation:** this is a small current-head regression screen. The earlier four-chunk P1.13 Q8 result used a different exported Q8 artifact (and reports a different tokenization count); do not interpret the numeric difference as a quality gain or regression. This result does not establish Inkling quality or support.
- **Evidence:** [raw PPL run output](evidence/2026-12-05-p1-127-fedora-qwen3-ppl.txt), [P1.126 CPU manifest and host inventory](evidence/2026-12-05-fedora-qwen3-cpu-benchmark.json), [pinned dataset provenance and prior protocol](evidence/2026-12-04-fedora-wikitext-parquet-fetch.txt), [P1.13 quality screen](2026-12-04-p1-13-qwen3-quality-report.md).

## Next

P1.128 — define and validate the smallest architecture-specific tokenizer/conversion boundary against the pinned Inkling fixture before any recurrent graph or adapter implementation.
