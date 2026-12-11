# P1.307 raw FFN state source audit

## Scope

Identify how the raw FFN mix-state values captured at slots 29 and 41 are formed in the pinned Inkling2 graph, so the next connector can target a source-derived upstream boundary.

## Findings

Pinned revision `171527522610996f5f0acf12334e185156ca8f44` and P1.293 evidence identify the state order as `blocks[-1]`, `blocks[-2]`, then current residual stream. `build_layer` preserves `inpSA = cur`; at attention residual block boundaries it appends `inpSA` to `blocks`, while intermediate layers add `inpSA + attn_out`. The FFN residual mixer then combines the recursive block stack and current stream. `mix_stack` RMS-normalizes each stream at epsilon `1e-6`, and `mix` scores the normalized stack with the learned `ffn_res_query`, applies softmax, and forms the weighted state mix.

The next raw-input computation boundary is therefore upstream production of those residual streams from layer attention outputs and recurrent convolution state. P1.307 does not attempt to reconstruct them.

## Validation

- `make audit-inkling-ffn-raw-state-sources` — passed. The audit verifies upstream revision, 12 source anchors, P1.293 validation identity and raw sidecar SHA-256.
- Targeted Ruff and Python byte compilation — passed.
- `make docs-check` and `git diff --check` — passed after this report and task ledger update.

## Hardware status

The direct SSH route to T5500 `192.168.0.203` failed with `No route to host` during the latest check, and ping received no response. The most recent reachable GPU inventory earlier in this turn showed GPU1 already idle (0 MiB, no compute process), with the user's `llama-server` on GPU0. No GPU task was launched; the V100 CC7.0/PTX8.0 and P0.7 power discrepancy gates remain.

## Evidence

- [Audit JSON](evidence/2026-12-06-p1-307-audit.json)
- [Audit script](../../scripts/audit_inkling_ffn_raw_state_sources.py)
- [P1.293 raw-state validation](evidence/2026-12-06-p1-293-validation.json)
- [P1.293 raw sidecar](evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz)
