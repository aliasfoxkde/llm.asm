# P1.310 — Raw FFN block-state source audit

## Result

The raw FFN mix trace has two earlier block states in addition to the current residual. Pinned source and capture metadata identify their producers:

- `block_previous_raw_state` is the initial token embedding passed through model RMSNorm and `token_embd_norm.weight`; this state is saved when the first block starts.
- `block_last_raw_state` is `l_out-5`, saved at the next block boundary after six layers.
- Both block-state captures are unchanged between recurrent visits 29 and 41, consistent with their being fixed prompt-derived values in this fixture.

The smallest next computation boundary is the eight-token BF16 embedding gather, F32 conversion, RMSNorm with the pinned epsilon, and elementwise F32 token norm weight. It can be compared directly with the captured `block_previous_raw_state`. Deriving `l_out-5` requires computing the first six layers and is a much larger step.

## Evidence and validation

`make audit-inkling-ffn-block-state-sources` passed. The audit verifies pinned upstream revision and source anchors, SHA-256 identities for the P1.293 raw trace, tokenizer fixture and tensor inventory, expected tensor descriptors, raw state roles/shapes/operations, and equality of static state values across visits. Full evidence is in [the audit JSON](evidence/2026-12-06-p1-310-audit.json).

Ruff and Python byte-compilation pass for the audit script. No model payload was opened or hashed by this task; the tensor inventory is metadata evidence only.

The T5500 was reachable by direct IP during this task. GPU1's separate `t5500-turbo-gpu1.service` was stopped as previously authorized; passive follow-up showed GPU1 at 0 MiB/0% with a reported 150 W cap. GPU0's service and 14.8 GiB allocation were left untouched. The snapshot is [here](evidence/2026-12-06-p1-310-t5500-gpu-state.txt). No GPU kernel was run: the V100 is CC7.0 while current project PTX targets CC8.0+, and P0.7 physical integration evidence remains unresolved.

## Scope boundary

This task audits source lineage. It does not compute token embeddings, execute full Inkling inference, validate GPU execution, or produce performance numbers. The P1.309 CPU branch still relies on captured block-state inputs and residual operands.

## Next task

P1.311: compute the eight prompt-token embedding rows and source-compatible token normalization against the captured `block_previous_raw_state`; first confirm exact tensor layout/offset semantics and keep the large model read bounded to the required rows after establishing artifact identity.
