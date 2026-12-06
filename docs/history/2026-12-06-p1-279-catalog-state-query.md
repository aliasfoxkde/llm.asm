# P1.279 catalog-bound state-mix query

## Result

The layer-11 learned state-mix query `blk.11.ffn_res_query.weight` is now loaded through `InklingTensorCatalog` and `VerifiedTensorPayloads`, replacing the captured query as the AVX2/FMA operator input. The catalog descriptor is F32/type 0, rank 1, shape `(2304,)`, 9,216 bytes at offset `6,005,480,576`; raw payload SHA256 is `f32dc0dd1bbaf5f51eeaadffe754f8f4985581a23e66c506c0567b10371f406d`. The payload matches the pinned capture bytewise at slots 29 and 41.

The AVX2/FMA state mix remains bitwise exact against the captured probabilities and mixture. The computed mix is passed through C control, RMS, catalog-bound FFN norm weighting and the existing CPU FFN branch. The full branch command passes its 55,296 input bridge values, 192 routes, projection, aggregation, convolution, and recurrent state/replay checks.

## Evidence

- [FFN validation JSON](evidence/2026-12-06-p1-279-ffn-validation.json)
- [P1.278 state-mix validation](evidence/2026-12-06-p1-278-state-mix-validation.json)
- [Build record](evidence/2026-12-06-p1-279-build.txt)
- [Quality record](evidence/2026-12-06-p1-279-quality.txt)
- [Composition harness](../../scripts/verify_inkling_control_norm_ffn_branch.py)
- [Catalog and verified payload reader](../../scripts/inkling_tensor_views.py)

## Boundary and next task

This removes the learned query vector from capture-fed inputs. The normalized state stack, controller gates/message, routing IDs/weights and recurrent references remain captured. There is still no complete layer graph, full-model inference, or performance baseline. **Next: P1.280 — audit the remaining state-mix/controller captures and identify the smallest source-supported weight/input replacement, including its catalog descriptor and executable operator seam.**
