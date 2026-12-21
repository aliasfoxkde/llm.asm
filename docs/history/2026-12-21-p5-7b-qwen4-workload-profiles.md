# P5.7b Qwen4 Workload Profiles

**Date:** 2026-12-21
**Hardware:** T5500 (2x V100 16GB, Xeon X5675)
**Model:** Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (56.5 GB, 3.0625 bpw)
**Runtime:** Upstream llama.cpp commit 72a780e

## Measurements

### GPU1 (V100, 40 layers offloaded, 2 threads)

| Context | Prefill (tok/s) | Decode (tok/s) | Notes |
|---------|----------------|----------------|-------|
| 512     | 38.76 ± 0.10   | 5.97 ± 0.17    | 3 repetitions |
| 2048    | 41.29 ± 4.89   | 5.87 ± 0.07    | 3 repetitions |

### CPU

CPU benchmark not completed: model requires ~56 GB RAM and T5500 has 96 GB system RAM, but CUDA initialization occurs even with `-ngl 0`. CPU-only measurement requires runtime configuration that disables CUDA backend entirely.

## Scope Limits

- **Model:** Qwen4-35B-A3B IQ3_XXS only; not Inkling or project-supported runtime
- **Context:** 512 and 2048 tokens; longer contexts not measured
- **Quality:** No quality validation; throughput-only measurements
- **Batch/concurrency:** Single-request measurements; batch profiling not completed
- **Task-specific:** No coding, reasoning, or domain-specific task measurements

## Evidence

Raw CSV output from `llama-bench`:

```
build_commit,build_number,cpu_info,gpu_info,backends,model_filename,model_type,model_size,model_n_params,n_batch,n_ubatch,n_threads,cpu_mask,cpu_strict,poll,type_k,type_v,n_gpu_layers,n_cpu_moe,split_mode,main_gpu,no_kv_offload,flash_attn,devices,tensor_split,tensor_buft_overrides,load_mode,lazy_mode,embeddings,no_op_offload,no_host,repack,fit_target,fit_min_ctx,n_prompt,n_gen,n_depth,test_time,avg_ns,stddev_ns,avg_ts,stddev_ts
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","40","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","512","0","0","2026-12-21T08:45:37Z","13210692185","34394517","38.756660","0.100774"
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","40","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","0","128","0","2026-12-21T08:46:30Z","21467435467","600160683","5.965679","0.169517"
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","40","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","2048","0","0","2026-12-21T08:47:53Z","50040248314","1781587533","41.289183","4.894373"
"72a780e","1","Intel(R) Xeon(R) CPU           X5675  @ 3.07GHz","Tesla V100-SXM2-16GB","CUDA","/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf","qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw","56487824896","56376690560","2048","512","2","0x0","0","50","f16","f16","40","0","layer","0","0","-1","auto","0.00","none","auto","auto","0","0","0","1","0","0","0","128","0","2026-12-21T08:50:25Z","21807401581","276304562","5.870199","0.074898"
```

## Conclusion

Partial P5.7b evidence: GPU throughput measurements for Qwen4 at 512 and 2048 token contexts. Full acceptance requires:
- CPU baseline measurements
- Batch/concurrency profiling
- Longer context measurements (4K, 8K, 16K+)
- Quality validation
- Task-specific cost/latency measurements
