# SA8.2 Baseline vs Optimized Prompt-Construction Benchmark

**Date:** 2026-12-11
**Branch:** stable (base commit at run time `9cd8099`; benchmark script and this evidence are committed together)
**Run id:** `e3d12482c32c`
**Host:** AMD Ryzen 7 5700U (16 threads), Linux 6.12.107+deb13-amd64
**Tokenizer:** `models/qwen3-0.6b/tokenizer.json` (sha256/16 `aeb13307a71acd8f`)
**Model (phase-2 reference):** `models/qwen3-0.6b-q8_0.asmbin` (sha256/16 `20b8484b445c7632`)
**Raw data:** [`2026-12-11-sa8-benchmark-raw.json`](2026-12-11-sa8-benchmark-raw.json)

## What is compared

Two prompt-construction strategies for a single persistent session, under
identical model, tokenizer, template, tools, context and output caps
(`docs/benchmarks/README.md` protocol):

- **baseline** — cumulative history: full `render_chat` + full tokenizer
  `encode` of the entire conversation every turn. This is the production path
  wired in `scripts/server.py` (`prompt_builder`).
- **optimized** — append-only `TokenLedger` with template-aware segments: the
  stable system/tools preamble and each finalized message block are tokenized
  once and cached; only new blocks plus the small assistant-opener suffix are
  tokenized per turn. Token IDs are stitched from cached segments.

The optimized path is **oracle-checked every turn**: the stitched token-ID
sequence must equal the baseline's full-render/full-encode sequence
byte-for-byte. Any divergence is a hard failure.

## Method

- Workload: deterministic 40-turn conversation (system prompt, 2 tool
  definitions, 4 tool-call rounds, Unicode and code snippets in user turns).
  The conversation grows append-only, so finalized message blocks are a stable
  prefix across turns.
- Interleaved: per turn, baseline then optimized, across 5 iterations
  (200 measured turns), 3 warmup turns on a throwaway ledger.
- Phase 1 (this report) is CPU-side prompt construction. Engine-side latency
  and KV-prefix reuse are a separate measurement (SA0.4 engine baseline); both
  arms send the engine identical token IDs, so engine-side prefill is not an
  arm difference.

## Results

### Correctness (oracle)

| Check | Result |
|---|---|
| Measured turns | 200 |
| Token-ID oracle failures | 0 |
| Segmenter string-invariant failures | 0 |
| All match | **yes** |

The incremental path produces byte-identical token IDs to full
re-render/re-encode on every measured turn.

### Construction latency (per turn)

| Arm | median | p95 | p99 |
|---|---|---|---|
| baseline | 3.066 ms | 5.963 ms | 7.033 ms |
| optimized | 0.504 ms | 0.683 ms | 0.841 ms |

Per-turn speedup: **median 6.16x**, p95 9.48x, max 11.05x. The minimum
(0.88x) is the cold first turn of each iteration, where the optimized path has
nothing cached yet and pays per-segment tokenizer-call overhead; it is not
representative of steady state.

Where the time goes (median):

| baseline | | optimized | |
|---|---|---|---|
| render (templating) | 0.067 ms | segment (templating) | 0.103 ms |
| encode (full history) | 3.005 ms | sync (new blocks only) | 0.334 ms |
| | | suffix | 0.026 ms |
| | | stitch | 0.030 ms |

The baseline spends ~98% of construction time re-encoding the full history.
The optimized path eliminates that: it tokenizes only new content. Templating
(string rendering) is comparable in both arms and is **not** optimized in this
prototype — the win is tokenization, not rendering.

### Token overhead

| Metric | baseline | optimized |
|---|---|---|
| Total tokens tokenized (200 turns) | 259,440 | 12,170 |
| Ratio | — | **21.32x less** |
| Per-turn tokens (median) | 1,293 | 61.5 (new only) |
| Per-turn range | 228 → 2,369 | 20 → 76 |

Baseline tokenization volume grows quadratically (it re-encodes the whole
conversation, 228 → 2,369 tokens over 40 turns). Optimized volume stays
roughly constant per turn (~60 new tokens) because only new content is
tokenized. The cumulative ratio therefore grows with conversation length.

### Memory overhead

| Metric | value |
|---|---|
| baseline last-turn prompt text | 11,155 chars (re-rendered every turn) |
| optimized ledger segments (last turn) | 84 |
| optimized ledger retained token IDs (last turn) | 2,362 |

Trade-off, stated honestly: the optimized path **retains** token IDs across
segments (~2,362 ints at turn 40) that the baseline does not retain (it
re-encodes each turn). It spends bounded memory to avoid unbounded repeated
computation. For a long session this is favorable; the ledger can be
compacted/checkpointed (see `TokenLedger.export_state`) if retention becomes
a concern.

## Honest limits

- Phase 1 measures CPU-side prompt construction only. It does not measure
  engine prefill/decode latency or KV-prefix reuse; those are engine
  properties identical for both arms (same token IDs) and are covered by the
  SA0.4 engine baseline.
- The prototype's segmenter re-renders the full message list each turn to
  compute block hashes; rendering is not incremental. Caching rendered blocks
  is a further optimization not claimed here.
- The optimized path makes several small tokenizer calls per turn (one per new
  segment); per-call overhead is included and is why the cold first turn is
  not faster.
- Numbers are from one host (Ryzen 7 5700U). They are repeatable on this host,
  not a cross-hardware claim. Tokenization volume is deterministic (identical
  across runs); latency varies slightly with machine state.

## Reproduce

```
python3 scripts/session_benchmark.py
```

Writes `docs/sessions/evidence/2026-12-11-sa8-benchmark-raw.json` (manifest +
per-turn records + summary). Exit code 0 iff the oracle matched on every turn.
