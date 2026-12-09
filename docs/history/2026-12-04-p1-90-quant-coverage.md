# P1.90 per-variant quantization coverage reconciliation

- **Date:** 2026-12-04
- **Status:** complete for decoder/reader code reconciliation and explicit variant-specific gaps.
- **Artifacts:** the official IQ3_S file and IQ3_XXS file are both 704-tensor variants at repository revision `f0da1097633dd7c2f5733e4077cff861be122245`. The IQ3_S manifest hash is `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`; the IQ3_XXS hash is pinned as `f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea` and was not recomputed in the recent range tasks.
- **Finding:** both artifacts have 15 GGML type IDs, but per-type counts differ. Examples: IQ4_XS 10 vs 37, IQ3_XXS 6 vs 2, and IQ2_S 3 vs 6. P1.91 has since validated all ten IQ3_S-variant IQ4_XS tensors; P1.93 validated the two IQ3_S-variant IQ2_XS tensors; P1.95 validated the three IQ3_S-variant IQ1_S tensors; P1.96 validated them through the reader; P1.97 validated the three IQ3_S-variant IQ2_S tensors; P1.98 validated them through the reader; P1.99 validated all six IQ3_S-variant IQ3_XXS tensors. Decoder/reader implementations now exist for all 15 types, but actual parity evidence covers different subsets of the two artifacts.
- **Evidence:** the [machine-readable matrix](evidence/2026-12-04-p1-90-quant-coverage.json) contains every per-type count and actual-parity count; the [human summary](evidence/2026-12-04-p1-90-quant-coverage.txt) links those subsets to prior task evidence. The deterministic [audit and tests](../../scripts/audit_inkling_quant_coverage.py) check counts and artifact separation.
- **Blockers:** no complete Inkling2Loop converter/runtime exists. Architecture mapping, recurrent execution, tokenizer/template and adapter application remain absent. Q2_0 stays behind the converter architecture gate. P1.61 T5500 network reachability and P0.7/P0.10 GPU gates remain unresolved; no GPU stress or hybrid scheduling was run.
- **Reconciliation:** P1.119 captured `general.architecture=inkling2_loop` from the exact IQ3_XXS header and confirms all reader-parity gaps outside Q2_0 are closed: 701/704 tensors for IQ3_S and 698/704 for IQ3_XXS. See the [Q2_0 gate assessment](2026-12-04-p1-119-q2-0-architecture-gate.md).

## Next atomic task

**P1.91 — validate all ten IQ4_XS tensors in the IQ3_S artifact variant against the pinned standalone Python/C decoder, retaining hashes and metadata only.**
