# TriAttention research and prototype

Status: research branch with a CPU/NumPy scoring oracle. No production inference path is modified.

TriAttention is a promising KV-cache retention strategy for longer-running reasoning and agent sessions. It predicts which cached keys are likely to matter to future queries using calibrated pre-RoPE query statistics, a RoPE-aware trigonometric score, a norm correction, and periodic top-B selection. It does not replace dense attention; it reduces the set of K/V rows that dense attention reads.

## Documents

- [Technical audit](technical-audit.md): paper, algorithm, upstream implementation, and benchmark caveats.
- [Integration fit](integration-architecture.md): current llm.asm attention/cache layout and the changes required for safe compaction.
- [Roadmap](roadmap.md): staged research, prototype, implementation, and promotion path.
- [Task register](tasks/phase-ta.md): atomic tasks and acceptance criteria.
- [Agent handoff](handoffs/2026-12-08-triattention-handoff.md): bounded implementation instructions.
- [Source lock](source-lock.json): exact upstream/base revisions audited for this work.

## Research oracle

The scripts/triattention_reference.py file independently expresses the core score, GQA aggregation, deterministic token selection, and compact-to-prefix reference operation. It is intended as a mathematical/test oracle, not a performance implementation.

Run from the repository root:

    python -m unittest -v scripts.test_triattention_reference

The reference uses NumPy and float64 so the scoring and selection logic can be checked independently of CUDA, PTX, or a model download.

## Current recommendation

Continue with standard dense Qwen3 RoPE attention as the first target. Do not integrate this into Inkling's relative-bias/sink attention path or any hybrid SSM/linear-attention model. Keep the feature opt-in and retain full-KV as the exact baseline.

The most important implementation boundary is separating monotonically increasing absolute token position (for RoPE) from compact KV slot/count (for cache storage and attention iteration). Merely moving retained rows to the front of the existing full-size allocation does not reclaim device memory.
