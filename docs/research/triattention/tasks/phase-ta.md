# Task register — TriAttention

Branch: research/triattention-kv-compression-2026-12

Status values: not started, in progress, blocked, complete.

| ID | Task | Status | Acceptance / dependency |
|---|---|---|---|
| TA0.1 | Lock upstream paper, code, license, and target llm.asm revision | complete | Exact SHAs captured in source-lock.json |
| TA0.2 | Audit standard Qwen3 attention, RoPE, KV storage, allocation, server prefix reuse, and snapshots | complete | Findings in technical-audit.md and integration-architecture.md |
| TA1.1 | Implement float64 NumPy score reference | complete | Independent post-RoPE K scoring with Q statistics and future offsets |
| TA1.2 | Implement GQA normalize-then-max reference | complete | Per-query-head z-score then group aggregation |
| TA1.3 | Implement deterministic selection and protected regions | complete | Prefix/recent window preserved and impossible budget rejected |
| TA1.4 | Implement reference K/V compaction with absolute-position map | complete | K/V move together; original positions preserved |
| TA1.5 | Add direct-RoPE algebra, layout, GQA, selection, and shape tests | complete | All tests pass in the research environment |
| TA2.1 | Define exact model/calibration artifact schema | not started | Include model hash, architecture, QK norm, RoPE config and tool provenance |
| TA2.2 | Capture pre-RoPE Q after QK norm from target dense Qwen3 model | not started | Calibration semantics match runtime exactly |
| TA2.3 | Compare HF calibration stats with native/exported runtime behavior | not started | Quantized/exported model mismatch quantified |
| TA3.1 | Build agent-centric quality and retrieval workload suite | not started | Tool outputs, code navigation, old facts and multi-turn tasks |
| TA3.2 | Compare full KV, recent-window, and TriAttention under matched settings | not started | Report quality/recall vs budget/cadence |
| TA4.1 | Specify absolute-position / compact-slot state transitions | not started | Includes append-after-prune and restore |
| TA4.2 | Prototype compact cache state across all layers | not started | Layer-consistent retained positions |
| TA5.1 | Standalone native GPU scoring parity harness | not started | Matches float64 oracle within declared tolerance |
| TA5.2 | GPU TopK and paired K/V physical compaction | not started | Stable results; actual memory reclaimed |
| TA5.3 | RTX 5060 Ti and V100 scoring/compaction benchmark | not started | Matched batch-one measurements |
| TA6.1 | KV8 score-scale correctness and ranking study | not started | Compared with FP32 baseline |
| TA6.2 | KV16 / KV8 retention-combination benchmark | not started | Separate accuracy/memory/latency results |
| TA7.1 | Reconcile session API, engine prefix reuse and sparse KV lineage | blocked | Review with single-session branch / PR #5 |
| TA7.2 | Design versioned compressed KV snapshot/restore | not started | Old ASKV snapshots fail closed |
| TA7.3 | Integrate optional engine mode | blocked | Depends on TA4–TA7.2 and explicit source ownership review |
| TA8.1 | Agent workload promotion report and go/no-go | not started | Reproducible matched benchmark and quality evidence |

## Immediate follow-up

TA2.1 and TA2.2 are the next research tasks. Do not modify production attention code until calibration identity and offline quality behavior are established.
