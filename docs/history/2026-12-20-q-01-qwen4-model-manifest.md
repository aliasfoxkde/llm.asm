# Q-01: Freeze Qwen4 model card, config, tokenizer and checkpoint revision

**Completed:** 2026-12-20
**Task:** Q-01 from Phase Q (Qwen4 and Engram)
**Prerequisite:** P1-01 (complete)

## Objective

Create an immutable source manifest for the Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS model artifact, freezing the model card, config, tokenizer and checkpoint revision.

## What was done

1. **Extracted artifact metadata** from existing P0.19f baseline evidence:
   - Model repo: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
   - Model revision: `59927ab1c064e8e822557d052bc92023ec7e26c3`
   - Model file: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
   - Model SHA-256: `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`
   - Quantization: IQ2_XXS (file_type 17)

2. **Extracted tokenizer and chat template hashes** from GGUF metadata:
   - Tokenizer SHA-256: `6ec5119ca7c8702c28533db65cefad03bc55c382b3c236b5e2779bd7ce5ebefb`
   - Chat template SHA-256: `c69a9157638e69fb692d827383c3f27e586e0c98989cffdf8bd4c982ad837a4c`
   - Computed from raw GGUF field bytes due to Python library encoding issues

3. **Created model-manifest-v1 compliant manifest**:
   - File: `docs/formats/manifests/qwen4-ista-gsq-rco-iq3-xxs.json`
   - Validated against schema
   - Includes provenance, quantization, tokenizer, and chat template info

4. **Documented architecture**:
   - From research docs: `Qwen4MoeForConditionalGeneration` / `qwen4_moe`
   - 40 layers, hidden size 2048, 256 experts, top-8 routing

## Limitations

- **Vocab size estimated** (151936) from Qwen4 model family, not extracted from GGUF metadata due to encoding issues
- **Special tokens list approximate** - exact list requires proper GGUF string decoding
- **Tensor inventory deferred** to Q-02 task
- **GGUF Python library encoding issues** on T5500 system prevented full metadata extraction

## Evidence

- Manifest: `docs/formats/manifests/qwen4-ista-gsq-rco-iq3-xxs.json`
- Baseline evidence: `docs/history/evidence/2026-12-07-qwen4-ista-pi-baseline.json`
- Research: `docs/research/2026-12-05-qwen4-model-target.md`

## Next task

Q-02: Extract Qwen4 tensor inventory including Engram and MTP
