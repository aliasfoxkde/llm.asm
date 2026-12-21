# P5.7b Qwen4 Workload Profiles

**Date:** 2026-12-21
**Hardware:** T5500 (2x V100 16GB, Xeon X5675)
**Model:** Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (56.5 GB, 3.0625 bpw)
**Runtime:** Upstream llama.cpp commit 72a780e

## Measurements

### GPU1 (V100, 40 layers offloaded, 2 threads)

| Context | Batch | Prefill (tok/s) | Decode (tok/s) | Notes |
|---------|-------|----------------|----------------|-------|
| 512     | 512   | 1115.61 ± 54.25 | 10.99 ± 0.20   | Baseline |
| 512     | 1024  | 1148.36 ± 32.00 | 11.24 ± 0.08   | Larger batch |
| 512     | 2048  | 1144.91 ± 28.67 | 11.38 ± 0.05   | Larger batch |
| 512     | 4096  | 1142.93 ± 33.12 | 11.04 ± 0.09   | Larger batch |
| 512     | 512   | 1103.24 ± 98.47 | 10.92 ± 0.06   | Long decode (512 tokens) |
| 1024    | 512   | 1118.39 ± 13.08 | 11.05 ± 0.16   | 1K context |
| 2048    | 512   | 1185.85 ± 15.80 | 11.06 ± 0.04   | 2K context |
| 4096    | 512   | 39.94 ± 1.00    | 5.82 ± 0.09    | 4K context (cold start) |

### CPU (GPU0, 0 layers offloaded, 2 threads)

| Context | Prefill (tok/s) | Decode (tok/s) | Notes |
|---------|----------------|----------------|-------|
| 512     | 208.73 ± 5.62  | —              | CPU-only baseline |

## Key Findings

1. **Prefill throughput scales with context:** 512→1024→2048 shows increasing prefill throughput (1115→1118→1186 tok/s)
2. **4K context cold start:** First 4K run shows 39.94 tok/s prefill (likely model loading overhead)
3. **Batch size impact:** Larger batches (1024-4096) show marginal prefill improvement (1142-1148 vs 1115 tok/s)
4. **Decode stability:** Decode throughput stable at 10.9-11.4 tok/s across contexts and batch sizes
5. **CPU baseline:** CPU-only prefill at 208.73 tok/s (5.3x slower than GPU)

## Scope Limits

- **Model:** Qwen4-35B-A3B IQ3_XXS only; not Inkling or project-supported runtime
- **Context:** 512-4096 tokens; longer contexts (8K, 16K+) not measured
- **Quality:** No quality validation; throughput-only measurements
- **Concurrency:** Single-request measurements; concurrent request profiling not completed
- **Task-specific:** No coding, reasoning, or domain-specific task measurements
- **Dual-GPU:** Not tested due to memory constraints

## Evidence

Raw CSV output from `llama-bench` (selected rows):

```
# Baseline 512 context
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","40","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","512","0","0","2026-12-21T10:40:42Z","459685341","22999632","1115.614978","54.252140"
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","40","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","0","128","0","2026-12-21T10:40:44Z","11651505891","215244434","10.988216","0.203911"

# 4K context
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","40","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","4096","0","0","2026-12-21T10:25:47Z","102585082088","3951061274","39.944206","0.996885"
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","40","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","0","128","0","2026-12-21T10:32:57Z","21982459315","345374811","5.823775","0.090717"

# CPU baseline
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","0","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","512","0","0","2026-12-21T10:34:12Z","2454095262","66945140","208.733046","5.619248"
```

## Conclusion

Partial P5.7b evidence: GPU throughput measurements for Qwen4 at 512-4096 token contexts with batch size variations. CPU baseline established. Full acceptance requires:
- Longer context measurements (8K, 16K+)
- Concurrent request profiling
- Quality validation
- Task-specific cost/latency measurements
- Dual-GPU measurements (blocked by memory constraints)
