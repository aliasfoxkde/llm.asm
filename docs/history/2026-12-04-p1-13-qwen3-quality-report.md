# P1.13 — Qwen3 BF16/Q8/Q4_0 quality screen

- **Date:** 2026-12-04
- **Task ID:** P1.13 (screen complete for the supported Qwen3 architecture; Inkling remains blocked)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** repository `task-execution`, `hardware-inventory`, `benchmarking`, and `docs-maintenance` applied during this task sequence.
- **Tools:** Hugging Face Hub CLI/API, NASM/GCC production binaries, NumPy Q4 reference/exporter, PyTorch/Transformers FP32 reference, WikiText tokenization and PPL harness, Python/Make.
- **Sources:** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), pinned to `c1899de289a04d12100db370d81485cdf75e47ca`; [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext), pinned to `b08601e04326c79dfdd32d625aee71d232d685c3`.
- **Objective:** Establish a repeatable quality gate using real source weights, then decide which v3 Q4 candidate may proceed to CPU performance benchmarking.
- **Implementation:** Staged the 1.50 GB BF16 checkpoint and tokenizer under ignored `build/` (no model weights were added to Git). Added exact-parity batched Q4 matrix export with bounded NumPy intermediates and tests against the scalar oracle. Added JSON logit/KL quality reporting, a PyTorch BF16 WikiText PPL evaluator, and fixed the reference loader to work without Accelerate and with explicit attention masks. Kept Q4 all-model and Q4 projection experiments separate from the mixed embedding-only candidate.
- **Acceptance policy, declared before the final candidate run:** Mean logit cosine >=0.99 and top-1 agreement >=95% across ten fixed 32-token WikiText prompts; WikiText-2 raw PPL increase <=5% against source BF16 on four 512-token chunks; inspect an eight-token greedy continuation. This is a project screening threshold, not a universal model-quality claim.
- **Results:** Q8 passes (mean cosine 0.99937, min 0.99841, top-1 100%). All-Q4 fails (mean cosine 0.96875, min 0.95322, top-1 90%). Q4 embedding + Q8 projections passes (mean cosine 0.99254, min 0.98861, top-1 100%). Four-chunk PPL over 1,020 scored tokens: BF16 `20.2554 +/- 2.2637`, same-source Q8 `20.2141 +/- 2.2529`, Q4 embedding/Q8 projections `20.2029 +/- 2.2411`. The eight-token fixed continuation exactly matches BF16 for the passing candidate. Full numerical details and hashes are in the [evidence summary](evidence/2026-12-04-p1-13-qwen3-quality-summary.txt) and the linked machine-readable reports.
- **Validation:** The production AVX2 all-Q4 path matches the independent Python Q4 reference (cosine 1.0, max absolute logit error `3.05e-5`, same top-10 and 8/8 continuation). The Q4 embedding-only candidate passes the BF16 screen. The all-Q4 model remains experimental and is not quality-approved.
- **Next atomic task:** P1.14 — benchmark only the passing embedding-only Q4/Q8 mixed candidate against same-source Q8 on both CPU systems; preserve the all-Q4 failure as a rejected performance candidate.
- **Limitations:** These results validate Qwen3, not Inkling. Inkling source/adapter weights and runtime remain unavailable. The PPL sample covers four chunks; uncertainties overlap substantially. No GPU or hybrid work was performed.

## Evidence

- [Full quality summary and exact hashes](evidence/2026-12-04-p1-13-qwen3-quality-summary.txt)
- [BF16 ten-prompt logits](evidence/2026-12-04-p1-13-q8-logit-quality.json)
- [All-Q4 ten-prompt logits](evidence/2026-12-04-p1-13-q4-all-logit-quality.json)
- [Q4 embedding ten-prompt logits](evidence/2026-12-04-p1-13-q4-embed-logit-quality.json)
- [BF16 four-chunk WikiText PPL](evidence/2026-12-04-p1-13-bf16-ppl.json)
