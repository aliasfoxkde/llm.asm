# P1.241 — Expert down-projection coverage audit

## Findings

The pinned IQ3_S inventory assigns all 24 `ffn_down_exps` tensors shape `[1152,2304,128]`. Twenty-one are IQ4_NL; layers 0, 1 and 3 use Q2_0. The merged gate/up tensors use several other formats, and layer 11 uses IQ3_XXS. P1.185's all-token capture covers 45 IQ4_NL indexed graph nodes across exactly those 21 down-projection tensors, with all 64 routes per node active (8 selected experts × 8 prompt positions). The assembly projection matches its C oracle exactly; maximum difference from the pinned upstream CPU projection is `0.0008160769939422607`, below the fixed `0.005` tolerance.

P1.240 independently captures 73,728 SITU outputs for layer 11 at each of slots 11/29/41. The arithmetic coverage is complete for the model's IQ4_NL down projections, but cross-capture identity between the new SITU output and the P1.185 projection inputs, selected IDs and projection outputs has not yet been checked. That exact bridge is P1.242.

## Evidence

- [Machine-readable coverage audit](evidence/2026-12-06-p1-241-validation.json)
- [Model tensor inventory](evidence/2026-12-04-t5500-inkling-iq3s-tensors.json) and [model hash record](evidence/2026-12-04-t5500-inkling-iq3s.sha256)
- [P1.185 full-prompt projection result](evidence/2026-12-05-p1-185-alltoken-iq4-nl-projection.json) and [lineage](evidence/2026-12-05-p1-185-capture-lineage.txt)
- [Coverage audit verifier](../../scripts/audit_inkling_down_projection_coverage.py) and [tests](../../scripts/test_audit_inkling_down_projection_coverage.py)
- [Quality checks](evidence/2026-12-06-p1-241-quality.txt)

The 58 MB P1.185 trace remains in the local build artifact directory under the existing bulky-data policy. Its SHA-256 is pinned in P1.185 validation evidence. This audit checks the committed P1.185 result and does not replace the pending byte-level bridge.
