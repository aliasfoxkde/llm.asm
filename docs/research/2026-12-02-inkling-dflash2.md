# Research: Inkling-2-Mini, GGUF quantization, and DFlash2

**Research snapshot:** 2026-12-02  
**Target GPU:** NVIDIA RTX 5060 Ti 16 GB (Blackwell / sm_120), Fedora 44. Hardware details are planning inputs, not benchmark results.

## Executive summary

The current fork is a useful foundation: NASM host, handwritten PTX kernels, CUDA Driver API integration, GPU KV variants, tensor-core prefill and an OpenAI-compatible server. It is **not yet** a general GGUF runtime and it does **not** implement Inkling-2-Mini or DFlash2.

Inkling-2-Mini is a 26B-parameter looped MoE, not a conventional dense Qwen3 model. Its 24 decoder layers comprise a 6-layer prelude, a 12-layer loop core executed three times, and a 6-layer coda: 48 logical layer visits per token. Each loop pass owns attention KV and convolution state; later passes consume gated messages from earlier passes. It also has 128 routed experts with top-8 routing. Sources: [vLLM architecture recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini), [vLLM / Thinking Machines article](https://vllm.ai/blog/2026-11-20-inkling2-mini), [NVIDIA NeMo model coverage](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini).

Recommended approach:
1. Establish a llama.cpp reference on the target hardware.
2. Validate the exact Pi-adapted / GSQ-RCO targets and matching DFlash2 draft before porting.
3. Add a real per-tensor GGUF contract; the current ternary converter is not a general GGUF importer.
4. Implement Inkling's looped MoE execution with explicit pass-indexed state.
5. Add DFlash2 as a target-coupled draft/verify subsystem, distinct from native DSpark.
6. Optimize memory placement and PTX kernels only after correctness.

## 1. Current fork capability boundary

The GPU guide describes dense Qwen3-style models with head_dim 128 and other dimensions constrained to multiples of 512, plus a dedicated 2-bit repack path for ternary models. The engine has FP32, FP16 and int8 KV variants, tensor-core prefill and server support. See [GPU.md](../../01-qwen3-inference/GPU.md), [the CUDA/PTX fork](https://github.com/ryasrk/llm.asm), and [original llm.asm](https://github.com/alesha-pro/llm.asm).

Current boundaries:
- The primary model input is the project's internal model container, not arbitrary GGUF.
- The GGUF Q2 converter covers its specific ternary Q2/PQ2 workflow, not all Q2_K, IQ3_XXS or custom quant variants.
- The existing forward pass does not represent Inkling's loop controller, pass-indexed KV / convolution state, routed experts or inter-pass message reads.
- Existing roadmap R8 prompt-lookup / n-gram decoding is not DFlash2.
- GPU architecture compatibility does not imply model architecture, tokenizer, tensor type or speculative decoder compatibility.

The original project explicitly places CUDA rewrites and other accelerator ports in downstream forks, so this work belongs in aliasfoxkde/llm.asm.

## 2. Inkling architecture implications

| Property | Published description | Design consequence |
|---|---|---|
| Total parameters | 26B | Quantized weight placement is a major part of the 16 GB budget |
| Layers | 24 | Must represent prelude / loop / coda |
| Prelude / loop / coda | 0–5 / 6–17 / 18–23 | Three execution regions |
| Loop core | 12 layers, three passes | 36 core visits plus 12 outer visits = 48 |
| Attention and convolution state | Separate per loop pass | Cache identity must include layer and pass |
| Inter-pass communication | Gated messages from prior pass blocks | Not a simple residual loop |
| MoE | 128 routed experts, top-8 | Expert dispatch / gather / grouped GEMM required |
| Hidden size | 2,304 | Existing dense 512-multiple shape constraints do not directly fit all tensors |
| Attention | 24 Q / 8 KV heads, head dim 128 | Some dimensions align, but relative bias, gate, sink and local/full patterns still need implementation |
| Context | Up to 1M advertised for large-GPU serving | Do not inherit that limit; measure useful limits on 16 GB |

Published active-parameter counts use different conventions: vLLM reports 3.5B while NeMo reports 5B counting each loop pass. Neither should be used as a memory estimate. Full checkpoint size, state caches, activations, workspaces, graphs and the draft model all matter.

## 3. Target GGUF candidates

Owner-selected targets:
- [Pi-adapted Inkling-2-Mini GGUF](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GGUF): UD-Q2_K_XL and UD-IQ3_XXS candidates.
- [Pi-adapted GSQ-RCO GGUF](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GSQ-RCO-GGUF): IQ3_XXS candidate.

The exact inventories, tensor-type IDs, block layouts, tokenizer metadata and hashes of these two repositories were not independently verified in this research pass. Treat them as candidates, not as a verified compatibility matrix. Download the exact files and record revision, size, SHA-256, GGUF metadata and per-tensor type histogram before implementation.

For reference only, Unsloth's own Inkling GGUF table reports:

| Quant | Size | Mean KLD vs UD-Q8_K_XL | Same top token |
|---|---:|---:|---:|
| UD-Q2_K_XL | 9.14 GB | 0.0595 | 91.6% |
| UD-IQ3_XXS | 11.66 GB | 0.0269 | 94.7% |
| UD-Q3_K_XL | 13.63 GB | 0.0174 | 96.3% |
| UD-IQ4_XS | 15.73 GB | 0.0109 | 97.7% |

Source: [Unsloth Inkling GGUF quantization analysis](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF). These comparisons are against that publisher's UD-Q8_K_XL reference. They are not task accuracy and must not be presented as results for the metazero Pi-adapted / GSQ-RCO files.

Start with the smallest supplied target quant to establish loadability and memory, then evaluate IQ3_XXS for quality. The RTX 5060 Ti's 16 GB is not a 16 GB weight budget: reserve room for DFlash2, pass-indexed state, prefill workspace, activations, graph allocations, driver use and desktop display. If IQ3_XXS leaves insufficient headroom, test partial expert residency / CPU paging rather than silently converting all tensors to Q8.

## 4. DFlash2 draft model

The [Inkling-2-Mini DFlash2 GGUF package](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF) lists:

| Draft | Approximate size | Note |
|---|---:|---|
| BF16 | 1001 MB | Reference |
| Q8_0 | 538 MB | Closest quantized option to BF16 per model card |
| Q6_K | 418 MB | Intermediate |
| Q5_K_M | 357 MB | Intermediate |
| Q4_K_M | 300 MB | Smallest listed |

This is a paired draft model, not a standalone language model: it has no usable vocabulary head and requires the Inkling target. The package says current llama.cpp Inkling DFlash2 support is required (PR [ggml-org/llama.cpp #33073](https://github.com/ggml-org/llama.cpp/pull/33073), stated as merged 2026-11-26). Its example uses --spec-type draft-dflash2 and --spec-draft-n-max 7. The model card also warns that earlier copies lacked token_embd_norm.weight and yielded zero acceptance; re-download current artifacts.

The model card does not publish acceptance rates for each draft quant. Therefore:
- Use BF16 or Q8_0 as reference where memory allows.
- Test Q6_K, Q5_K_M and Q4_K_M by measured acceptance and end-to-end throughput.
- Record acceptance by proposal position and accepted tokens per verifier step.
- A draft length of 7 (or a block of up to 8) does not imply 7 or 8 accepted target tokens.
- Validate the draft against each Pi-adapted target. Fine-tuning or tokenizer changes may reduce acceptance.

Inkling also ships a native DSpark speculator according to the [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini). DSpark and DFlash2 are different methods and checkpoint paths. This fork's initial priority is DFlash2.

## 5. tinygrad

[tinygrad](https://github.com/tinygrad/tinygrad) has an NVIDIA runtime and documents a PTX interface (DEV=NV:PTX) for Ampere, Ada and Blackwell GPUs. See [runtime docs](https://docs.tinygrad.org/runtime/).

Use it as an isolated research harness for grouped expert GEMM, quantized dot products, attention fragments, cache transforms and fused elementwise operations. Compare outputs and end-to-end speed against the existing handwritten PTX. Do not make tinygrad a production dependency unless it produces a repeatable end-to-end win with correctness parity and an acceptable build / interop boundary.

## 6. Reference workflow

Use a llama.cpp build containing Inkling DFlash2 support as the external oracle:
1. Record its exact commit / build flags and verify PR #33073 is present.
2. Test each target without a draft first; begin text-only with no vision projector.
3. Record load time, prompt throughput, decode throughput, peak VRAM, idle VRAM, context and quality.
4. Add the matching DFlash2 draft. Start with Q8_0, then test smaller draft quantizations.
5. Record greedy parity, acceptance histogram, average accepted length, draft time, verifier time, end-to-end tok/s and peak VRAM for every target/draft pair.

Reference command shape:

~~~bash
llama-server \
  -m /models/inkling-target.gguf \
  --spec-draft-model /models/inkling-dflash2-draft-Q8_0.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 7 \
  -c 4096 -ngl 99
~~~

This is not a guaranteed 16 GB profile. Context, parallel slots, projector and draft allocations change VRAM. Begin with one slot and text-only.


## 8. Owner-selected Pi-adapted model variants and the 5060 Ti benchmark

The previous plan treated an RTX 5060 Ti baseline as entirely unmeasured. That is too broad: the Pi-adapted model card now contains a useful **external llama.cpp reference** on an RTX 5060 Ti 16 GB. It is not an llm.asm measurement and must be reproduced before treating it as a local baseline.

### Pi-adapted UD-IQ3_XXS + DFlash2

The [metazero Pi-adapted Inkling-2-Mini GGUF card](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GGUF) reports this controlled run:
- RTX 5060 Ti 16 GB, sm_120a;
- target quant: UD-IQ3_XXS;
- Q8_0 KV;
- temperature 0, seed 42, high reasoning effort;
- five held-out Terminal-Bench 2.1 prompts;
- llama.cpp commit 945245276.

| Mode | Decode tok/s | Relative to target-only | Acceptance |
|---|---:|---:|---:|
| Target only | 58.4 | 1.00× | — |
| DSpark Q8_0, n-max 3 | 84.9 | 1.45× | 56.8% |
| DFlash2 Q8_0, n-max 7 | 87.9 | 1.51× | 40.7% (~2.85 accepted tokens/round) |

The model card lists 121.3 tok/s as its best per-task result; do not present it as the mean. Five prompts are useful smoke/benchmark evidence, not a broad latency distribution. These are llama.cpp results, not llm.asm results.

The same card reports Pi training quality improvements on its upstream unquantized BF16+LoRA/vLLM path (Terminal-Bench 2.1 avg@3 44.2% to 56.9%; pass@3 56.2% to 70.8%). It also reports about 38–40% fewer output tokens and 33% fewer tool calls on solved-by-both tasks. These are not verified for the GGUF quantizations or llm.asm; use them as a reason to run an identical OMP task suite.

### Pi-spliced GSQ-RCO variant

The owner-supplied [Pi-adapted GSQ-RCO GGUF](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GSQ-RCO-GGUF) is the second target candidate. Its model card lists a Pi-spliced GSQ-RCO IQ3_S file at approximately 11.57 GB, with TB2.1 KLD 0.0277 and 92.9% same-top-1 against its Pi-adapted Q8 reference. The non-Pi GSQ-RCO IQ3_S control is approximately 11.43 GB, KLD 0.0287 and 92.9%. These are the card's stated comparisons; do not compare them directly with Pi UD-IQ3_XXS KLD because the quantization/reference contracts differ.

### Required same-hardware head-to-head

Run both target variants with the same:
- RTX 5060 Ti 16 GB system, driver, clocks, thermal state and llama.cpp commit;
- OMP version, tool/skill bundle, system instructions and model reasoning effort;
- prompt corpus, seed, temperature, top-p, output limit and context length;
- KV format and DFlash2 draft quantization;
- cold/warm cache conditions and repeated runs.

Compare target-only, DFlash2 and DSpark where each supported pair is available. Record task-success/completion, tool calls, input/output/reasoning tokens, wall time, TTFT, decode tok/s, draft acceptance by position, peak VRAM and memory headroom. Pin exact GGUF hashes/revisions and exact paired draft files.

Do not pick a winner from speed alone. The Pi-adapted target may reduce agent tokens/tool calls while GSQ-RCO may have a different quantization/quality profile. The product-relevant metric is **time and tokens to complete the same validated coding task**, with quality held constant.

## 9. Sources

- [CUDA/PTX fork](https://github.com/ryasrk/llm.asm)
- [Original llm.asm](https://github.com/alesha-pro/llm.asm)
- [Inkling vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini)
- [vLLM / Thinking Machines architecture article, 2026-11-20](https://vllm.ai/blog/2026-11-20-inkling2-mini)
- [NVIDIA NeMo model coverage](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini)
- [Unsloth GGUF quantization analysis](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
- [Owner-selected Pi-adapted target](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GGUF)
- [Owner-selected GSQ-RCO target](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GSQ-RCO-GGUF)
- [Inkling DFlash2 GGUF package](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF)
- [llama.cpp DFlash2 PR #33073](https://github.com/ggml-org/llama.cpp/pull/33073)
- [tinygrad runtime documentation](https://docs.tinygrad.org/runtime/)
