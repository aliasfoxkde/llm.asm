# P1.119 per-variant actual-reader coverage and Q2_0 architecture gate

- **Date:** 2026-12-04
- **Status:** complete for coverage reconciliation and source-backed gate documentation.
- **Artifact architecture:** re-fetched the exact IQ3_XXS header range `bytes=0-11977855`; its pinned SHA256 is unchanged. The parser now preserves all selected Inkling metadata and records `general.architecture=inkling2_loop`, matching the independently checked IQ3_S variant.
- **Coverage:** deterministic audit shows 701/704 tensors in the IQ3_S artifact and 698/704 in IQ3_XXS pass actual generic-reader parity. Every non-Q2_0 type is complete for both variants. The remaining Q2_0 inventory is three IQ3_S tensors and six IQ3_XXS tensors; no actual payload parity is claimed for them.
- **Source gate:** [`gguf_q2_to_asmbin.py:310`](../../scripts/gguf_q2_to_asmbin.py#L310) asserts `general.architecture == "qwen3"`; the following metadata helper and tensor mapping use Qwen3-specific names. The Inkling metadata checker independently requires `inkling2_loop` ([guard](../../scripts/check_inkling_loop_tensors.py#L25)). Q2_0 decoding code exists in the generic reader, but this does not establish an Inkling conversion path.
- **Unblock requirement:** implement a separate Inkling2Loop model mapping and conversion/runtime path from pinned architecture metadata, source graph/state semantics, exact 704-tensor inventory, tokenizer/template and adapter contract. Add metadata/tensor-shape tests and compare base and adapter logits before loading or quality claims. Do not remove or weaken the Qwen3 assertion as a proxy for that work.
- **Evidence:** [machine-readable per-variant matrix](evidence/2026-12-04-p1-90-quant-coverage.json), [exact IQ3_XXS header and metadata](evidence/2026-12-04-p1-105-iq3-xxs-full-inventory.json), [header fetch output](evidence/2026-12-04-p1-119-iq3xxs-architecture-header.txt), [regression](evidence/2026-12-04-p1-119-q2-0-gate-regression.txt), [runtime-gap contract](../research/2026-12-04-inkling2loop-runtime-gap.md).
- **Safety:** no converter gate was relaxed; no target commands, inference, benchmark, GPU stress or hybrid scheduling were run.

## Next atomic work

**P1.61 remains blocked:** retry only after the T5500 is reachable; the current SSH preflight fails with `No route to host`. P0.7 V100 physical integration and P0.10 idle RTX gates remain closed. The next implementation work must begin with the already accepted P1.37–P1.39 source-backed execution contract and the Inkling runtime-gap acceptance requirements.
