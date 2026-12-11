# P1.202 — Four convolution roles in shared recurrent state

- **Date:** 2026-12-05
- **Result:** complete; all four convolution roles at full-attention layer 11 were applied through the checked C API to one shared recurrent-state row for each of the three core passes.
- **Captures:** P1.201 K/V traces and six P1.202 attention-output/FFN-output traces use the same fixed prompt and planner visit `(layer=11, pass, slot)`. These are separate upstream CPU callback runs, then cross-checked and combined by the shared-state verifier.
- **Slices:** K `[0,1024)`, V `[1024,2048)`, attention output `[2048,4352)`, FFN output `[4352,6656)`. The row is contiguous and fully covered. Before each operator, the verifier snapshots the full row and confirms only that operator's slice changes.
- **Numerics and provenance:** all captured filter and projection payloads match hash-verified GGUF ranges. Static roles match captured upstream SSM_CONV equations within `1e-5`; dynamic K/V match the independent pinned source equation within `2e-5`. Every state tail matches its role's captured token tail.
- **State ownership:** passes use slots 11/29/41. Each shared-visit run leaves all other graph state slots unchanged. Individual captures also pass bitwise bulk/two-chunk/reset-replay checks.
- **Evidence:** [shared-state validation JSON](evidence/2026-12-05-p1-202-shared-visit-validation.json), [individual static validation summary](evidence/2026-12-05-p1-202-individual-validation.txt), [combined tests](evidence/2026-12-05-p1-202-tests.txt), [documentation checks](evidence/2026-12-05-p1-202-docs-check.txt), and six compressed static traces under `evidence/2026-12-05-p1-202-layer11-{attn,ffn}-pass{0,1,2}.tsv.gz`.
- **Boundary:** combined CPU scalar operator validation only; it does not execute the whole upstream model graph, generate tokens, apply adapters, assess quality, or measure performance.
- **Next:** P1.203, validate pass-specific shared convolution state across repeated visit calls (complete).
