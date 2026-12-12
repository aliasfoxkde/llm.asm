# Qwen4 RCO quantization and recurrent-loop adapter review

**Research snapshot:** 2026-12-05  
**Scope:** Two community Hugging Face listings and the source files they expose.  
**Status:** Independent documentation/research review. Reported benchmark figures below are uploader claims, not llm.asm reproductions.

## Executive summary

These two artifacts are useful for different parts of the llm.asm program:

1. **rkcth Radiance IQ4.3R-RCO** is a sophisticated deployment bundle. Its strongest ideas are Hessian/activation-calibrated quantization, per-module mixed-bit allocation, host-resident PLE, and packaging a target-aligned DFlash2 drafter with the quantized target. Its custom Radiance container and AMD RDNA4 measurements are not directly usable by the current llm.asm CUDA/PTX runtime.
2. **halofx Qwen4 Looping Adapter** is a small learned recurrent sidecar for frozen BF16 Qwen4. Its strongest contribution is a concrete, inspectable implementation of shared-weight recurrent passes with separate per-pass Gated DeltaNet and QSA cache ownership, low-rank cross-pass mixers and a learned exit gate. Its pilot is small and slightly slower than stock, and the WIP vLLM plugin currently rejects speculative decoding and several parallel/runtime modes.

**Priority takeaways:** study and reproduce the quantization methodology, not the .rad container; study the pass/state implementation, not the vLLM plugin as a drop-in runtime; compare this 8-layer loop with the separate 16-layer sliderforthewin loop; and evaluate loop depth, quantization and DFlash2 as separate variables before combining them.

---

## 1. Radiance IQ4.3R-RCO listing

Model: [rkcth/Qwen4-35B-A3B-Radiance-IQ4.3R-RCO](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4.3R-RCO)

Required runtime: [Radiance v2.5.0+](https://codeberg.org/StillDeadcode/radiance). The published artifact is a custom .rad container, not a standard GGUF model. The listing says Apache-2.0 and provides an explicit SHA-256 and quantization recipe.

### 1.1 What is included

The listing describes a Qwen4-35B-A3B model with:
- 40-layer hybrid architecture: three Gated DeltaNet (GDN) layers followed by one Qwen Sparse Attention (QSA) layer.
- 256 routed MoE experts, top-8 selected per token.
- Four HyperConnection streams (hc_count=4).
- Native Per-Layer Embedding (PLE) n-gram table.
- BF16 vision tower.
- A bundled Qwen4 DFlash2 drafter.
- IQ4.3R-RCO mixed-bit quantization.

The complete container is listed as 41.629 GiB (44.7 GB / 44,698,697,728 bytes). It combines model components, the large PLE table and the DFlash2 drafter. Do not mistake this for a 41.6 GiB GGUF.

### 1.2 What IQ4.3R-RCO means

- **bpw = bits per weight.** 4.30 bpw is an average storage budget, not a promise that every tensor uses exactly four bits.
- **Mixed-bit quantization.** Different layers/tensors receive different precision. More sensitive matrices get more bits; less sensitive matrices get fewer.
- **RCO = rate-distortion-optimized allocation** as described by the listing. It spends the available bit budget where quantization error damages the model most.
- **IQ4R-v4 / IQ4.3R-RCO** are Radiance-specific format names. Do not equate them with llama.cpp GGUF types such as IQ4_NL, IQ4_XS or Q4_K_M merely because the names look similar.
- The recipe uses u4/u5/u6 expert codes for different groups, rotated i8 for many trunk/drafter linears, FP8 E4M3 for the PLE table, and BF16 for selected sensitive components.

In plain terms: rather than make every part of the model equally small, the quantizer studies which weights matter most and spends extra precision there.

### 1.3 How the quantization was constructed

The model card reports this sequence:

1. **Calibration:** 530,432 tokens passed through the BF16 reference to collect 9,434 Gram/covariance-style statistics. It reports individual calibration statistics for 9,171 of 10,240 expert down-projection matrices, with pooled fallback for the rest, and no calibration misses across the reported routed experts.
2. **Hessian-aware GPTQ/MAD trellis quantization:** apply a calibrated quantizer to routed experts. The card reports an 11.38% KLD reduction against its uncalibrated IQ4R-v4 baseline.
3. **Mixed-bit budget allocation:** use a multiple-choice knapsack dynamic-programming procedure to choose among 4-, 5- and 6-bit expert units at a fixed average 4.300 bpw. The selected precision differs by layer/projection sensitivity.
4. **Preserve sensitive components:** retain rotated i8 or BF16 for trunk linears, shared experts, HyperConnection mixers, PLE key/value projections and vision components. Store the large PLE n-gram table as FP8 E4M3 in host RAM.

The key idea to borrow is the *process*: measure activation/weight sensitivity, assign a fixed storage budget, optimize bit allocation, and verify on held-out prompts. The exact RCO recipe, trellis codes and .rad format are implementation-specific.

### 1.4 What the quality numbers say

The uploader reports evaluation against the unquantized BF16 Qwen4 reference over 77 multi-domain documents and 64,761 scored token positions:

| Metric | IQ4.3R-RCO | Uniform IQ4R-v4 | Interpretation |
|---|---:|---:|---|
| Mean KL divergence | 0.020928 | 0.026182 | RCO is about 20.07% closer to BF16 by this metric |
| Top-1 agreement | 94.591% | 94.016% | Same most-likely token somewhat more often |
| Perplexity | 3.0018 | 3.0080 | Both close to BF16 PPL 2.9936 |
| Maximum KL | 4.152 | 11.032 | Fewer severe distribution outliers |

The card also reports:
- 70 of 77 evaluation documents improved in mean KL.
- An untouched 53-document holdout reported a 17.28% mean-KL improvement against IQ4R-v4-df2.
- Most listed domains improved, including Python, SQL, math, prose, long-context QSA and tool JSON.
- The small structured-JSON-table domain regressed by 6.93% in mean KL, despite a better median. This is a useful reminder to inspect distributions and per-domain tails, not only the aggregate.

**Important:** KLD and top-1 agreement measure how closely quantized next-token distributions follow the BF16 reference. They do not prove equal benchmark task success. The PPL and KL measurements use BF16 KV and zero speculative tokens; the speed tests use int8 KV and DFlash2. Quality and throughput are separate experiments.

### 1.5 What the speed numbers actually mean

The listing reports live results on AMD Radeon AI PRO R9700 32 GB (RDNA4/gfx1201), using Radiance, int8 KV and DFlash2 with three speculative tokens.

On two R9700 cards with tensor parallelism 2:
- Concurrency 1: 318.5 tok/s.
- Concurrency 8: 1,021.9 tok/s aggregate in its BetterBench sweep.

On one R9700:
- Concurrency 1: 240.3 tok/s.
- Concurrency 8: 632.8 tok/s aggregate.

These are not llm.asm results and not RTX 5060 Ti results. The concurrency-8 result is throughput across multiple concurrent requests, not one request decoding at 1,021 tok/s. The separate c=1 result is the closer single-request comparison.

The table labels T=0.6 and T=0.0 appear to refer to sampling temperature, not recurrent loop depth. Do not confuse this T with the loop-pass count used in recurrent-depth experiments; confirm the original run configuration before reusing the notation.

The uploader reports bit-exact greedy parity with its bundled DFlash2 path. That is a useful verification claim to reproduce, not independent validation.

### 1.6 Memory implications

The card says Radiance keeps the very large PLE n-gram table and token embeddings in system RAM:

| Component | Reported placement/size |
|---|---:|
| PLE n-gram table | 19.07 GiB system RAM, FP8 E4M3 |
| Token embeddings | About 0.95 GiB system RAM, BF16 |
| Total host RAM for these components | About 20.02 GiB |
| One 32 GB GPU, resident weights | 20.31 GiB |
| Two 32 GB GPUs, resident weights | 11.12 GiB per card |

This is a useful memory-partitioning pattern: don't force every large lookup table into VRAM when it can remain host-resident and only sparse rows are fetched. However, host residency moves pressure to RAM bandwidth, page pinning and transfer locality; it is not free.

**Fit against the known machines:**
- **RTX 5060 Ti 16 GB / 32 GB RAM:** the published single-GPU configuration needs 20.31 GiB of VRAM just for resident GPU weights, before useful KV headroom. It does not fit as published. The roughly 20 GiB host PLE/embedding allocation would also leave limited RAM for the OS and other work.
- **Dual V100 16 GB / 96 GB RAM:** the reported 2-GPU split of 11.12 GiB/card looks interesting as a *capacity hypothesis*, and host RAM is sufficient for the stated table. But the actual artifact is a Radiance .rad container with AMD RDNA4 benchmark evidence. There is no demonstrated V100/CUDA/Radiance compatibility. Do not assume it will run just because the per-card arithmetic is below 16 GiB.
- **Best use now:** treat its recipe, sensitivity measurements, host-resident PLE design and target-aligned DFlash2 bundle as research references. Porting the artifact itself is a separate project.

---

## 2. Halofx Qwen4 Looping Adapter

Model: [halofx/Qwen4-35B-A3B-Looping-Adapter](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter)

Source files:
- [Adapter implementation](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter/blob/main/qwen4_looping/adapter.py)
- [Frozen backbone/training loader](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter/blob/main/qwen4_looping/backbone.py)
- [vLLM loop integration](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter/blob/main/qwen4_looping/vllm_model.py)
- [Training script](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter/blob/main/qwen4_looping/train.py)

### 2.1 What it is

This is a small sidecar adapter for the original BF16 Qwen4-35B-A3B. The base model weights remain frozen. The listed safetensors adapter is about 3.15 MB and contains 1,572,869 trainable parameters.

It changes the forward pass by running a selected group of existing transformer layers repeatedly and passing learned information between passes. It is not a conventional full-model fine-tune and not simply a prompt that asks the model to think longer.

### 2.2 Which layers repeat

The adapter loops zero-based text-decoder layers 16 through 23: eight layers in total, arranged as two groups of four:
- three Gated DeltaNet layers;
- one QSA layer.

The PLE stem and all layers outside the loop run once. At loop depth 3, the original pass runs, followed by two repeated passes through those same eight layers.

This differs from the separate sliderforthewin Qwen4 looped adapter already documented in our research, which repeats a 16-layer core at layers 12–27. They are distinct architectures/adapters. Do not stack them or assume their sidecars are interchangeable.

### 2.3 How information moves between passes

The implementation exposes several useful ideas:

1. **Shared frozen weights:** the repeated passes reuse the same transformer weights. This keeps the sidecar small; it does not make repeated compute free.
2. **Per-stream carry:** a learned carry value transports information from the preceding pass into the next pass.
3. **Rank-32 projection:** learned low-rank projections compress the cross-pass update into a smaller intermediate width before projecting back to the hidden dimension.
4. **Residual mixers:** after layers 19 and 23, the adapter reads the corresponding state from the preceding pass and adds a normalized correction to the current pass.
5. **Four HyperConnection streams:** the mixers operate on Qwen4's four residual streams instead of treating the hidden state as one ordinary residual vector.
6. **Learned exit gate:** the final output blends the first-pass and repeated-pass outputs. The published gate value is 0.274351, so approximately 72.6% of the first-pass state and 27.4% of the final-pass state are blended into the downstream path.

In simple terms: run the middle section again, remember selected information from the previous run, use small learned correction layers to inject it, then decide how much of the revised answer to trust.

### 2.4 Recurrent state and cache handling

This is one of the most useful implementation details for llm.asm.

Each repeated pass has its own:
- Gated DeltaNet recurrent state;
- QSA key/value cache;
- QSA indexer/cache state.

The code creates repeated layer/module objects that share the weight modules but use distinct layer/cache identifiers. That means the adapter avoids duplicating the large model weights while keeping state from different passes isolated.

**Takeaway:** shared parameters do not imply shared recurrent state. A loop-aware runtime needs explicit per-pass state ownership, cache sizing, reset, rollback, batching and session isolation. Reusing the same GDN or QSA cache across passes without matching the trained architecture would change the model.

### 2.5 Training recipe and what was actually trained

The card reports:
- 800 GSM8K training examples and 200 MBPP training examples.
- An identity-initialized two-pass loop.
- A 15-step warm-start run.
- 25 verified CodeContests completions and four KL-only examples for a small refinement stage.
- Frozen stock-model logits used as a KL reference on matching prefixes.
- The exported adapter was trained at two passes.

The T=3 pilot adds another repeat at inference using the same adapter and exit gate. It is not a separately trained T=3 checkpoint. That distinction matters when comparing trained profiles.

The visible training set is small. Treat this as a useful minimal reference implementation, not evidence of a generally solved recurrent-depth training recipe.

### 2.6 Benchmark result and caveats

The card reports a 60-problem LiveCodeBench v6 pilot, with 20 problems per difficulty:

| Metric | Stock BF16 | Looped T=3 |
|---|---:|---:|
| Pass@1 | 31/60 (51.7%) | 32/60 (53.3%) |
| Easy / medium / hard | 19 / 9 / 3 | 19 / 10 / 3 |
| Hit completion token cap | 18 | 18 |
| Median request time | 87.1 s | 103.2 s |

The looped arm gained one net solved problem in this sample, but median request time was about 18.5% higher. The author notes four problems solved only by the loop and three solved only by stock.

Interpretation:
- This is a plausible quality/compute trade-off, not a speedup.
- A 60-problem sample with one generation per problem is too small to establish a robust quality difference.
- Both arms hit the 16,384-token completion cap on 18 examples, so long-answer/token-cap effects matter.
- The evaluation used one 80 GiB NVIDIA GPU, BF16 base weights and a custom Qwen4 vLLM build; it is not a local 16 GB result.
- The card labels the project work-in-progress.

### 2.7 Runtime limitations visible in the code

The included vLLM plugin currently:
- requires one pipeline-parallel stage;
- rejects expert-parallel load balancing (EPLB);
- rejects speculative decoding configurations;
- requires eager execution;
- requires language-model-only/text-only serving;
- rejects a QSA indexed-cache variant it does not support.

This is especially important for our plans: the adapter is not currently a DFlash2-enabled loop implementation. The card's own source says speculative decoding needs separate loop-cache validation. Its code is valuable as a reference, but not a production-ready drop-in for our target stack.

The model card pins a custom NVIDIA Qwen4 vLLM build and a specific base revision. Reproduction must pin both, plus the adapter SHA-256.

---

## 3. Simple glossary

| Term | Plain-English meaning | Why it matters |
|---|---|---|
| MoE (Mixture of Experts) | A model has many specialist subnetworks but activates only selected experts for each token | Low active compute does not mean all weights disappear from memory |
| A3B | Roughly 3 billion active parameters in this 35B-total model | Useful for estimating compute, not total storage |
| Gated DeltaNet / GDN | A recurrent/linear-attention layer that maintains a compact running state instead of a full standard attention KV history | Every repeated loop pass needs correctly isolated state |
| QSA | Qwen's sparse/indexed attention component | Its key/value and indexer caches must also be tracked per pass |
| PLE | Per-Layer Embedding; here, a large n-gram lookup table used by the base model | A huge part of the model can be host-resident rather than GPU-resident |
| HyperConnection | Multiple parallel residual streams with learned mixing | The loop adapter must preserve all four streams |
| LoRA | Low-rank updates that adapt existing model weights using small matrices | A small sidecar can change behavior without storing a full copy of the model |
| Low-rank projection | Compress a large vector into a smaller rank-sized representation, then expand it again | Cheap way to carry selected information between passes |
| Exit gate | A learned scalar that mixes the original and revised output | Controls how much the recurrent pass influences the final representation |
| Safetensors | A tensor checkpoint file format | Halofx's adapter is a small sidecar, not a complete model |
| Quantization | Store weights using fewer bits than BF16/FP16 | Reduces storage and often memory traffic, with a possible quality cost |
| bpw | Average bits per weight | Lets mixed-precision artifacts be compared by average storage rate |
| Hessian / Gram statistics | Measurements of how changes to weights affect outputs, estimated from calibration activations | Helps identify which weights can tolerate aggressive quantization |
| GPTQ | A post-training quantization method that uses second-order sensitivity information to reduce output error | Useful foundation for calibration-aware weight compression |
| Trellis quantization | A structured codebook/search method that selects compact representations for groups of values | Can improve compression quality, but the exact MAD/TCQ details are Radiance-specific |
| FWHT / Hadamard rotation | An efficient orthogonal transform that redistributes large channel outliers across a group | Can make low-bit quantization less sensitive to a few extreme channels |
| Mixed-bit allocation | Give sensitive tensors more bits and less-sensitive tensors fewer bits | Better use of a fixed average bit budget |
| Knapsack optimization | Choose a set of upgrades under a fixed storage budget to maximize benefit | The listing uses dynamic programming to allocate precision |
| KLD / KL divergence | A measure of how different two probability distributions are | Lower means quantized next-token probabilities are closer to BF16 |
| Perplexity | A measure of how surprised a model is by test text | Useful language-model metric, not a substitute for task success |
| Top-1 agreement | Fraction of positions where two models choose the same most-likely next token | Simple measure of greedy prediction similarity |
| FP8 E4M3 | An 8-bit floating-point format with four exponent and three mantissa bits | A compact option for large lookup tables |
| RTN | Round-to-nearest quantization | Simple baseline; the listing found it preferable for some tensors to more complex GPTQ settings |
| DFlash2 | A speculative drafter that proposes multiple tokens for the target model to verify | Can improve decode throughput if draft cost and acceptance rate are favorable |
| KV cache | Stored attention keys/values from prior tokens | Reusing it avoids recomputation; recurrent loops require careful state ownership |
| Tensor parallelism (TP) | Split model tensors/experts across multiple GPUs | Requires correct sharding and efficient communication; c=8 multi-request load is a different test |

---

## 4. What llm.asm should take from these listings

### High priority: adopt the ideas

1. **Sensitivity-aware mixed precision.** Build per-module/per-expert calibration statistics and allocate a fixed bpw budget by measured output sensitivity. Keep a uniform-quant baseline and compare each change independently.
2. **Quantization manifests at tensor granularity.** Record each tensor's format, bit width, block layout, scale dtype, transforms, calibration identity and decoder/kernel requirements. A single model-wide label such as “IQ4” is insufficient.
3. **Negative ablations are first-class evidence.** The RCO card documents methods it rejected, including GPTQ on the trunk and a trellis-order setting that hurt structured JSON. Preserve these findings rather than repeating them.
4. **Host-resident PLE.** Explore pinned/mmap host backing, batched sparse row fetches, cache locality and prefetch. Measure CPU memory bandwidth and latency on both the 13600K and X5675.
5. **Per-pass state ownership.** For recurrent Qwen4, create explicit pass-indexed GDN state, QSA KV and indexer-cache slots. Share weights safely; never alias mutable recurrent state.
6. **Exit-gate ablations.** Test stock-only, repeated-only and learned blending. Record gate calibration and quality by task family.
7. **Target-aligned DFlash2.** Store the exact target hash, adapter hash, quant recipe, draft hash, tokenizer and verifier contract together. Do not assume a drafter trained against BF16 is equally effective against every quantized target.

### Medium priority: investigate

- Quantize the drafter itself, but verify the acceptance distribution and exact greedy/sampling behavior.
- Compare independent expert execution with grouped expert kernels under mixed bit widths.
- Evaluate host RAM capacity and sparse PLE lookup locality before attempting multi-GPU or remote PLE.
- Compare the 8-layer Halofx loop, 16-layer sliderforthewin loop, and loop-free target using the same frozen base revision, tasks, sampling, budgets and evaluators.
- Evaluate loop depth only where it beats the best external-reasoning baseline at the same quality floor.

### Do not do

- Do not try to load the .rad file as GGUF or assume Radiance's IQ4R types are already supported by llm.asm.
- Do not assume the R9700 benchmark transfers to an RTX 5060 Ti or V100.
- Do not equate concurrency-8 throughput with single-request token speed.
- Do not infer a loop speedup from a small parameter count or smaller adapter file.
- Do not share GDN/QSA cache state between passes simply because weights are shared.
- Do not combine the Halofx adapter with another loop adapter without an explicit training/compatibility experiment.
- Do not enable DFlash2 on the Halofx plugin until its stated speculative-cache limitation is resolved and verified.

---

## 5. Recommended atomic follow-up work

These are proposals for the existing branch task register; all begin as todo.

### Quantization / RCO research (QX)

| ID | Task | Acceptance evidence |
|---|---|---|
| QX-01 | Audit the Radiance recipe and document its per-tensor format/layout requirements | Parsed tensor/quant manifest and unsupported-format list |
| QX-02 | Build a calibration harness for per-layer/per-expert Gram/Hessian sensitivity | Reproducible calibration traces on a small supported model |
| QX-03 | Compare uniform quantization with sensitivity-aware mixed-bit allocation at equal bpw | Held-out KL, top-1, PPL and task-quality report |
| QX-04 | Prototype a budget allocator for quant upgrades using knapsack/DP | Same bit budget, improved held-out distortion or a documented no-win |
| QX-05 | Evaluate rotated quantization/FWHT for selected matrix families | Numerical parity/tolerance, kernel cost and end-to-end measurements |
| QX-06 | Define mixed-precision artifact manifest and decoder dispatch contract | Valid/invalid fixtures; mismatched kernel formats fail safely |
| QX-07 | Prototype host-resident PLE with sparse-row batching and prefetch | Lookup p50/p95, bandwidth, page faults, cache hit-rate and task quality |
| QX-08 | Evaluate a target-matched quantized DFlash2 drafter | Exact verifier tests, per-position acceptance, committed tok/s and memory report |

### Recurrent loop adapter research (I)

| ID | Task | Acceptance evidence |
|---|---|---|
| I-15 | Audit Halofx adapter/source and compare it with the 16-layer Qwen4 loop adapter | Layer/state/parameter/exit-gate comparison matrix |
| I-16 | Specify pass-indexed GDN, QSA KV and indexer-cache ownership | State-lifecycle diagram and cache-size accounting |
| I-17 | Reproduce stock and Halofx T=2/T=3 reference runs | Pinned base/plugin/adapter revisions and matching task harness |
| I-18 | Train and compare distinct T=2 and T=3 profiles | Separate training manifests; held-out quality/latency curves |
| I-19 | Test state isolation, cancellation, rollback, prefix caching and batched sessions | No cross-pass/session state leakage; exact replay tests |
| I-20 | Ablate rank, carry, mixer placement and exit gate | Quality/latency/memory contribution of each component |
| I-21 | Integrate speculative decoding only after loop-cache contract is proven | Exact greedy and sampling semantics; end-to-end win over non-speculative looped target |

## 6. Suggested experiment order

1. Reproduce the Halofx adapter with its exact BF16 base revision and pinned vLLM build on available 80 GB-class reference hardware if accessible; otherwise reproduce correctness first on a smaller compatible target and clearly label the scale difference.
2. Build a clean comparison against stock, Halofx's 8-layer loop and the separate 16-layer loop adapter. Include T=1, T=2 and only trained/evaluated higher-depth profiles.
3. Capture per-pass cache/state sizes and loop compute time; quantify whether the gain is worth the added work.
4. Reproduce the RCO quantization *method* on a model small enough for local iteration, using llm.asm's existing CPU/PTX references. Do not begin by porting the custom .rad file.
5. Evaluate quantized targets and aligned draft models separately, then combine them only after each passes its own quality/correctness gate.
6. Use the resulting fixed-profile measurements to train/calibrate AIC and phase-aware worker policies.

## 7. Sources and provenance

### Primary model listings
- [Radiance IQ4.3R-RCO model card](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4.3R-RCO)
- [Radiance quantization recipe](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4.3R-RCO/blob/main/qwen4-35b-a3b-superquant-rco43-df2.recipe)
- [Halofx looping adapter card](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter)
- [Halofx adapter.py](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter/blob/main/qwen4_looping/adapter.py)
- [Halofx backbone.py](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter/blob/main/qwen4_looping/backbone.py)
- [Halofx vLLM integration](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter/blob/main/qwen4_looping/vllm_model.py)
- [Halofx training script](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter/blob/main/qwen4_looping/train.py)

### Related loop reference
- [Sliderforthewin looped Qwen4 report](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/)
- [Sliderforthewin looped Qwen4 adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)

### Interpretation limits

All quantitative measurements in this document are attributed to the relevant model-card authors. This review has inspected the visible cards, recipe and Halofx source files; it has not independently downloaded the 44.7 GB .rad artifact, run Radiance, trained an adapter, or reproduced either benchmark. Revalidate revisions, hashes, runtime support and licenses before implementation.


## Related Qwen4 expert-pruning research

The separate [Qwen4 CodeSec-REAP-25pct review](2026-12-qwen4-codesec-reap-review.md) expands the expert-pruning track with REAP, HOPE, RAZOR, domain-conditioned calibration and defensive CodeSec evaluation. It also records the model-card access limitation: Mubit-specific configuration and benchmark claims remain unverified until its exact card/files can be inspected.
