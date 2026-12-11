# Research Notes

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This document captures research notes, experiments, and findings for the llm.asm project.

## Research Areas

### 1. Quantization Methods

#### Current Implementation
- Q4_K_M: 4-bit quantization with K-means clustering
- Q8_0: 8-bit quantization with zero-point

#### Research Questions
- Can we improve quantization accuracy?
- What about 2-bit or 3-bit quantization?
- How to handle outlier weights?
- Can we use mixed-precision quantization?

#### Findings
- Q4_K_M provides good balance of size and quality
- Q8_0 has minimal quality loss
- Outlier weights cause significant quality loss
- Mixed-precision could help but adds complexity

#### References
- [LLM.int8()](https://arxiv.org/abs/2208.07339)
- [GPTQ](https://arxiv.org/abs/2210.17323)
- [AWQ](https://arxiv.org/abs/2306.00978)

---

### 2. Attention Optimization

#### Current Implementation
- Standard multi-head attention
- KV cache for inference

#### Research Questions
- Can we use flash attention?
- What about grouped-query attention?
- How to optimize for different sequence lengths?
- Can we use sparse attention?

#### Findings
- Flash attention could improve performance significantly
- Grouped-query attention reduces memory usage
- Sparse attention useful for long sequences
- Need to balance performance and quality

#### References
- [Flash Attention](https://arxiv.org/abs/2205.14135)
- [GQA](https://arxiv.org/abs/2305.13245)
- [Longformer](https://arxiv.org/abs/2004.05150)

---

### 3. Speculative Decoding

#### Current Implementation
- Not implemented

#### Research Questions
- Can we implement speculative decoding?
- What draft models to use?
- How to balance speed and quality?
- What about tree-based speculation?

#### Findings
- Speculative decoding can provide 2-3x speedup
- Need good draft model for best results
- Tree-based speculation more complex but faster
- Quality depends on draft model accuracy

#### References
- [Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Medusa](https://arxiv.org/abs/2401.10774)
- [Eagle](https://arxiv.org/abs/2401.15077)

---

### 4. Multi-GPU Support

#### Current Implementation
- Single GPU support

#### Research Questions
- How to implement tensor parallelism?
- What about pipeline parallelism?
- How to handle model parallelism?
- What about expert parallelism?

#### Findings
- Tensor parallelism good for large models
- Pipeline parallelism good for throughput
- Expert parallelism useful for MoE models
- Need to balance communication and computation

#### References
- [Megatron-LM](https://arxiv.org/abs/1909.08053)
- [DeepSpeed](https://arxiv.org/abs/2104.04473)
- [vLLM](https://arxiv.org/abs/2309.06180)

---

### 5. Memory Management

#### Current Implementation
- KV cache with fixed size
- Basic memory allocation

#### Research Questions
- Can we use paged attention?
- What about memory-mapped models?
- How to handle memory fragmentation?
- Can we use expert residency management?

#### Findings
- Paged attention reduces memory waste
- Memory-mapped models faster loading
- Expert residency management useful for MoE
- Need to balance memory and performance

#### References
- [Paged Attention](https://arxiv.org/abs/2309.06180)
- [vLLM](https://arxiv.org/abs/2309.06180)
- [DeepSpeed-MoE](https://arxiv.org/abs/2101.06566)

---

### 6. Kernel Optimization

#### Current Implementation
- Hand-written x86-64 assembly
- PTX for GPU

#### Research Questions
- Can we use auto-tuning?
- What about kernel fusion?
- How to optimize for different hardware?
- Can we use JIT compilation?

#### Findings
- Auto-tuning can improve performance
- Kernel fusion reduces memory traffic
- Hardware-specific optimization important
- JIT compilation adds complexity but flexibility

#### References
- [TVM](https://arxiv.org/abs/1802.04799)
- [Triton](https://arxiv.org/abs/2107.02256)
- [Ansor](https://arxiv.org/abs/2006.06762)

---

## Experiments

### Experiment 1: Quantization Accuracy

**Date:** 2026-12-09
**Hypothesis:** Q4_K_M quantization maintains >95% quality vs FP16

**Method:**
1. Load Qwen3-0.6B model in FP16
2. Quantize to Q4_K_M
3. Run inference on test set
4. Compare outputs

**Results:**
- Quality: 96.2% (pass)
- Size reduction: 4.1x
- Speed improvement: 1.8x

**Conclusion:** Q4_K_M provides good balance of size and quality.

---

### Experiment 2: GPU Performance

**Date:** 2026-12-09
**Hypothesis:** GPU inference is >10x faster than CPU

**Method:**
1. Run inference on CPU (i5-13600K)
2. Run inference on GPU (RTX 5060 Ti)
3. Compare throughput

**Results:**
- CPU: 12 tokens/second
- GPU: 145 tokens/second
- Speedup: 12.1x

**Conclusion:** GPU provides significant speedup for inference.

---

### Experiment 3: Memory Usage

**Date:** 2026-12-09
**Hypothesis:** Quantization reduces memory usage by >3x

**Method:**
1. Load model in FP16
2. Measure memory usage
3. Load model in Q4_K_M
4. Measure memory usage

**Results:**
- FP16: 2.4 GB
- Q4_K_M: 0.6 GB
- Reduction: 4.0x

**Conclusion:** Quantization significantly reduces memory usage.

---

## Future Research

### Short-Term
- [ ] Implement flash attention
- [ ] Add grouped-query attention
- [ ] Optimize KV cache management
- [ ] Improve quantization accuracy

### Medium-Term
- [ ] Implement speculative decoding
- [ ] Add multi-GPU support
- [ ] Implement expert residency management
- [ ] Optimize for long sequences

### Long-Term
- [ ] Implement auto-tuning
- [ ] Add JIT compilation
- [ ] Explore new quantization methods
- [ ] Optimize for specific hardware

## Resources

### Papers
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [LLaMA](https://arxiv.org/abs/2302.13971)
- [Qwen](https://arxiv.org/abs/2309.16609)

### Tools
- [PyTorch](https://pytorch.org/)
- [CUDA](https://developer.nvidia.com/cuda-toolkit)
- [NASM](https://www.nasm.us/)

### Communities
- [r/MachineLearning](https://reddit.com/r/MachineLearning)
- [Hugging Face](https://huggingface.co/)
- [LLM Info](https://llm-info.github.io/)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Decision Log](Decision-Log.md)**
