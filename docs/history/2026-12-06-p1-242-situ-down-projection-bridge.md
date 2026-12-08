# P1.242 — Exact SITU-to-down-projection capture bridge

## Result

For each of layer-11 state slots 11, 29 and 41, the P1.185 route capture matches the corresponding P1.240 SITU output across all 73,728 F32 values. The 64 selected expert IDs match P1.231 bitwise. All 147,456 P1.185 upstream down-projection values match the P1.240 `ffn_moe_down` tensor bitwise, and that full tensor also matches the earlier P1.234 expert-output capture bitwise.

The P1.185 run independently validates the IQ4_NL row projection against the in-tree assembly/C oracle exactly and against upstream within `0.005`. This bridge connects those route-level results to the SITU activation and top-k choices from the same fixed prompt and state visits. The P1.185 full trace is local under the bulky-data policy; the verifier pins its SHA-256 and the committed P1.185 validation JSON records the source and numerical result.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-242-validation.json)
- [Verifier](../../scripts/verify_inkling_ffn_situ_down_projection_bridge.py) and [deterministic tests](../../scripts/test_inkling_ffn_situ_down_projection_bridge.py)
- [P1.185 IQ4_NL projection result](evidence/2026-12-05-p1-185-alltoken-iq4-nl-projection.json) and [trace lineage](evidence/2026-12-05-p1-185-capture-lineage.txt). The bulky full route trace was local-only and is not present in this checkout; its hash and provenance are recorded in the committed validation evidence.
- [P1.231 selected expert capture](evidence/2026-12-06-p1-231-topk.tsv.gz)
- [P1.234 expert-output capture](evidence/2026-12-06-p1-234-weighted.tsv.gz)
- [P1.240 model-backed SITU capture](evidence/2026-12-06-p1-240-situ.tsv.gz)
- [Quality checks](evidence/2026-12-06-p1-242-quality.txt)

## Boundary and next work

This proves the fixed-prompt layer-11 path across independently captured upstream tensors and the in-tree IQ4_NL projection oracle. It does not validate the merged IQ3_XXS gate/up matrix arithmetic, run the complete `llm.asm` model runtime, generate text, measure performance, or establish GPU/hybrid support. Next: P1.243 audits whether the selected layer-11 IQ3_XXS gate/up projection has any project decoder/row-kernel arithmetic coverage and scopes the next implementation or validation.
