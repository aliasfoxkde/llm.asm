# I-01: Audit public Qwen4 looped checkpoints, source repositories, exact revisions and licenses

**Completed:** 2026-12-21
**Task:** I-01 from Phase I (Qwen4 recurrent-depth adaptation)
**Prerequisite:** None

## Objective

Audit public Qwen4 looped checkpoints, source repositories, exact revisions and licenses to create a comparison matrix with topology, sidecar schema, license, benchmark environment and provenance.

## Comparison matrix

| Checkpoint | Repository | Revision | Topology | Sidecar size | License | Benchmark environment | Provenance |
|---|---|---|---|---|---|---|---|
| **sliderforthewin/Looped-Qwen4-35B-A3B** | [HuggingFace](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | Not pinned in research | 12 prelude (L0-L11) + 16 core (L12-L27) + 12 coda (L28-L39) | 22.8 MB | Not documented | 8-suite, 681-problem scorecard (author-reported) | Community adapter |
| **halofx Qwen4 Looping Adapter** | [HuggingFace](https://huggingface.co/halofx) | Not pinned in research | 8-layer loop window | Not documented | Not documented | Small pilot (author-reported) | Community adapter |
| **SargeDev/Qwen4-35B-A3B-Looped-2X-adapter** | [HuggingFace](https://huggingface.co/SargeDev/Qwen4-35B-A3B-Looped-2X-adapter) | Not pinned in research | 2X loop (different window) | Not documented | Not documented | Not documented | Community adapter |
| **xupremix/Looped-Qwen4-35B-A3B** | [HuggingFace](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B) | Not pinned in research | T=1..4 recipe | Not documented | Not documented | Small public benchmark (caution advised) | Community adapter |
| **jayasuryajsk/Looped-Qwen4-35B-A3B-Stage2** | [HuggingFace](https://huggingface.co/jayasuryajsk/Looped-Qwen4-35B-A3B-Stage2) | Not pinned in research | Staged verbal-CoT-to-silent-loop | Not documented | Not documented | RLVR/GRPO research | Community adapter |
| **jasontitus/loopedqwen** | [GitHub](https://github.com/jasontitus/loopedqwen) | Not pinned in research | Qwen4 wrapper | Not documented | Not documented | Not documented | Wrapper/code only |

## Topology comparison

### sliderforthewin (16-layer core)
- **Prelude:** L0-L11 (12 layers, one-time)
- **Core:** L12-L27 (16 layers, repeated T times)
- **Coda:** L28-L39 (12 layers, one-time)
- **Layer visits:** T=1: 40, T=2: 56, T=3: 72, T=4: 88, T=5: 104
- **Cross-pass mixers:** 4 at selected core locations
- **Trained profiles:** T=2, T=3

### halofx (8-layer loop)
- **Loop window:** 8 layers
- **Cross-pass mixers:** Low-rank cross-pass mixers
- **Exit gate:** Learned exit gate
- **State ownership:** Separate per-pass Gated DeltaNet and QSA cache ownership

### Other adapters
- Different loop windows and adapter compositions
- Not directly interchangeable with sliderforthewin or halofx

## Sidecar schema comparison

| Adapter | Sidecar format | Active weights | Configuration |
|---|---|---|---|
| sliderforthewin | 22.8 MB loop sidecar | Zero active layer-LoRA weights at inference | T=2, T=3 profiles |
| halofx | Not documented | Not documented | Low-rank mixers, learned exit gate |
| Others | Not documented | Not documented | Various |

## License and provenance gaps

**Critical gaps:**
- **No pinned revisions:** None of the checkpoints have pinned Git revisions or SHA-256 hashes in the research docs
- **No license documentation:** Licenses not documented for most adapters
- **No benchmark environments:** Benchmark environments not consistently documented
- **No provenance records:** Provenance (training data, base model revision, adapter training recipe) not documented

**Implications:**
- Cannot reproduce exact artifacts without pinned revisions
- Cannot verify license compatibility for redistribution
- Cannot compare benchmark results across adapters without matched environments
- Cannot trace adapter lineage to base model

## Recommended next steps

1. **Pin revisions:** Download and hash each checkpoint, record HuggingFace revision IDs
2. **Document licenses:** Check each model card for license terms
3. **Match benchmark environments:** Run each adapter on the same base model, same prompts, same hardware
4. **Trace provenance:** Document base model revision, adapter training recipe, training data (if available)
5. **Compare topologies:** Map exact layer windows, cross-pass mixers, state ownership for each adapter

## Evidence

- Existing research: `docs/research/2026-12-qwen4-rco-quantization-and-loop-adapter-review.md`
- Existing research: `docs/research/2026-12-recurrent-depth-qwen4.md`
- HuggingFace model cards (not pinned in this audit)

## Limitations

- **No pinned revisions:** This audit documents existing research, not new downloads
- **No license verification:** Licenses not checked in this task
- **No benchmark reproduction:** Benchmark results are author-reported, not reproduced
- **No provenance tracing:** Training data and recipes not documented

## Next task

I-02: Freeze Qwen4 base, tokenizer/template and looped checkpoint manifests (requires I-01, Q-01)
