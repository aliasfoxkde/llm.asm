# TriAttention integration architecture for llm.asm

## Scope

First target: standard dense Qwen3 RoPE attention using the current GPU/PTX inference path. Keep the feature experimental and opt-in. The CPU path should eventually share the same logical semantics, but GPU proof should not wait on a full server rewrite.

Do not target Inkling's special learned relative-bias/attention-sink path, Qwen3.5/Bonsai hybrid attention, or MLA in the first implementation. Those architectures need separate derivations and cache semantics.

## Required state model

Every layer/KV head needs a logical retained sequence independent of absolute token positions.

Track at least:

- absolute_position_next: next model position; never decreases or compacts.
- kv_len: number of retained entries currently in the cache.
- kv_capacity: physically allocated retained-entry capacity.
- kv_slot -> original_position: mapping for retained entries.
- prompt_prefix_len: immutable protected prompt prefix in the initial conservative mode.
- generated_retained_count: retained generated entries, excluding protected prompt entries.
- tokens_since_prune: cadence counter, updated from confirmed generated tokens only.
- calibration/model identity and active budget/cadence/policy version.

K and V must always be selected, moved, restored, and evicted as a paired entry. All layers must agree on the same kept token positions for a token-level GQA selection policy.

## Position and storage semantics

Current flow (simplified):

1. Q/K are projected and QK-normalized.
2. Q/K receive RoPE using the absolute token position.
3. K/V are stored at a cache row derived from that same position.
4. attention reads cache rows from zero through the current position.

TriAttention changes only the storage/retention part:

1. Q/K still receive RoPE using the original absolute position.
2. K/V are written to the next compact KV slot.
3. attention reads [0, kv_len) in compact-slot order.
4. pruning selects retained entries and compacts their K/V rows.
5. absolute_position_next continues increasing and is never reset to kv_len.

Never apply RoPE using a compact slot. Never treat compact slot number as an original model position.

## Prompt policy

Use a conservative v1 policy:

- Preserve the complete prompt/prefill prefix.
- Compress only generated decode entries.
- Keep a configurable recent generation window.
- Require a generated-suffix budget large enough for the protected recent window, or define an explicit total-retained budget that accounts for protected prefix tokens. Do not mix these two meanings.
- If the prompt itself exceeds the configured memory capacity, fail clearly or use a separately designed prompt compaction mode. Do not silently discard prompt tokens.

This mirrors the current TensorRT-LLM integration's documented prompt-prefix preservation and avoids conflating prompt compression with decode-history compression. It also means memory savings will depend on the ratio of prompt KV to generated KV. A later experimental prompt-pruning policy must be tested separately.

## Physical memory reclamation

The current cache allocation follows CTX_MAX_SEQ; moving selected rows to the front is not enough to release VRAM.

A design must choose and prove one of the following:

1. Allocate/grow a bounded cache sized for protected prompt capacity plus retained decode budget and cadence slack, with a plan for the initial prefill footprint.
2. Use a real paged/block allocator that can return evicted blocks to the device allocator.
3. After prefill/initial compression, migrate retained rows into a smaller allocation, update every layer pointer/graph parameter, then release the old allocation. Account for peak memory during migration.

The current contiguous arena and captured CUDA graphs make pointer changes non-trivial. Do not claim physical memory savings until device memory allocation/free or block reclamation is measured.

## Prefix reuse and session API

The current server's longest-common-prefix logic assumes the cached token IDs and KV rows describe the same dense prefix. A compressed cache contains a sparse subset of prior token positions, so that assumption no longer holds.

Before server integration, agree on a session-aware protocol:
- one logical session owns one cache state;
- continuation requests identify the session and expected revision;
- the engine validates the session/model/template identity;
- the engine appends only the new suffix and does not infer a sparse KV lineage from a full prompt LCP;
- any fork, rewrite, identity change, or unsupported restore causes an explicit cold rebuild or a verified checkpoint restore.

The session optimization workstream (PR #5) provides a related coordinator contract, but this branch must remain independently reviewable. Integrate only after both contracts are reconciled.

## Calibration artifact

Calibration metadata must bind stats to the actual model/runtime contract:

- model file hash and exported model format/version;
- architecture identifier and layer/head dimensions;
- Q/K projection and QK-normalization semantics;
- head_dim and RoPE pairing style;
- RoPE theta, scaling mode, factor, original context, and exact frequency table;
- calibration tool version, dtype, data fingerprint, token count, and capture method.

The upstream script captures Q before RoPE from a Hugging Face model. For llm.asm, validate that those statistics remain representative for the exported/quantized model. A later native calibration hook can capture Q from the actual model runtime to remove this uncertainty.

## KV8 and KV16

Treat quantization and token retention as independent dimensions.

First prove scoring and selection in float32 KV. Then test KV16 and KV8 separately. If scoring directly from quantized K, apply each row's scale and prove score/top-k equivalence against the float32 K reference. Do not reuse attention quantization logic blindly for score arithmetic.

## Snapshot and restore

The current ASKV v1 format stores a dense cached-token prefix and K/V rows in matching order. A compressed cache requires a new version or companion manifest carrying:

- session revision / transcript head;
- absolute model position;
- retained original token positions and token IDs;
- compact KV length and capacity;
- protected prompt-prefix boundary;
- model and calibration identity;
- KV quantization/format;
- integrity checksums and commit marker.

A v1 reader must reject compressed snapshots rather than silently misinterpret them. Preserve a full transcript independently of retained KV; KV is an inference accelerator, not the source of truth for conversation history.
