# TriAttention implementation roadmap

## Guiding strategy

Prove the mathematics and quality first, then prove cache semantics, then reclaim memory, and only then optimize the scoring/compaction kernels. No production default changes until matched quality and performance results exist on the target devices.

## TA0 — Source and baseline lock

- Verify paper, upstream source and license.
- Pin the llm.asm base commit and all inspected source blobs.
- Record standard Qwen3 attention/cache call sites and current baseline metrics.
- Define exact model target and evaluation prompts.

Exit: reproducible baseline and source map.

## TA1 — Independent mathematical reference

- Implement float64 NumPy scoring from post-RoPE K and calibrated pre-RoPE Q statistics.
- Implement per-query-head GQA z-score/max aggregation.
- Implement deterministic protected-prefix/recent-window selection.
- Implement reference compact-to-prefix K/V movement with original absolute-position mapping.
- Test against direct RoPE dot products and layout variations.

Exit: deterministic CPU tests pass; reference is explicitly not runtime code.

## TA2 — Calibration and model identity

- Calibrate only a supported dense Qwen3 model first.
- Verify Q capture is before RoPE and after QK norm, matching runtime semantics.
- Include model hash, architecture, RoPE and calibration provenance in the artifact.
- Compare upstream Hugging Face calibration statistics with native llm.asm capture or captured activations where feasible.
- Quantify per-head MRL and reconstruction correlations on representative code, reasoning, chat, and tool-heavy text.

Exit: calibration artifact validated against the exact model export and frequency layout.

## TA3 — Quality-first offline pruning evaluation

- Compare full attention, simple recent-window eviction, and TriAttention.
- Use the exact serving tokenizer, template and model.
- Evaluate synthetic retrieval, needle-in-long-code, cross-file references, tool-output recall, long repository tasks, math/reasoning, and multi-turn agent sessions.
- Sweep prompt-prefix policy, budget, cadence and recent window.

Exit: defined Pareto frontier for task success/recall, memory and runtime scoring cost.

## TA4 — Logical cache-slot prototype

- Introduce a reference cache state separating absolute position from compact KV slot.
- Validate append, prune, append-after-prune, EOS, context boundary and restore.
- Keep original position/token mapping for each retained entry.
- Validate every layer uses the same selected token set.

Exit: model-visible position semantics remain correct after repeated compaction.

## TA5 — Native scoring and physical compaction prototype

- Port scoring to a standalone GPU test harness first.
- Establish FP32 oracle parity before lower precision.
- Implement deterministic TopK and K/V paired compaction.
- Prove actual physical memory/block reclamation, not just logical length reduction.
- Test RTX 5060 Ti first; separately test the bounded V100/Volta route.

Exit: reproducible speed and memory reduction with full correctness evidence for cache movement.

## TA6 — KV8/KV16 combinations

Measure the four baselines independently:
- full KV FP32;
- full KV quantized (KV8 / KV16);
- TriAttention FP32;
- TriAttention quantized.

Validate score calculations using quantization scales and monitor ranking stability.

Exit: determine whether combining retention and quantization adds value or compounds quality loss.

## TA7 — Engine/session integration

Requires an explicit interface review with the current server, snapshot implementation, and single-session workstream.

- Separate absolute position from compact KV length.
- Replace dense-LCP assumptions for compressed sessions with explicit session/revision identity and sparse KV lineage.
- Version snapshots and add cold rebuild/restore behavior.
- Keep full conversation transcript independent from KV cache.
- Preserve full-attention mode as an exact reference/fallback.

Exit: one persistent agent session safely continues across compaction and restart.

## TA8 — Promotion and default policy

- Run batch-one and interactive agent benchmarks on target hardware.
- Use repeated/interleaved matched runs.
- Publish quality, recall, TTFT, decode latency, scoring cost, compaction cost, peak/resident VRAM and total task completion time.
- Set default budget/cadence only from measured workload behavior.
- Keep feature disabled automatically for unsupported architectures or calibration mismatches.

Exit: explicit go/no-go decision and a reviewed integration PR.
