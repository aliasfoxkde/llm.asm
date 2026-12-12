# ARM64 and mobile inference research plan

## Objective

Investigate whether llm.asm can run efficiently on ARM64 CPUs and mobile accelerators, with small models as the first practical deployment target. The user's target device is a 2025 Moto G Stylus 5G with Snapdragon 6 Gen 3 (SM6475-AB), Adreno 710, 8 GB physical RAM and 256 GB storage. Treat those as target inventory, not proof of NPU/GPU operator coverage.

## Platform references

- [MLC LLM](https://github.com/mlc-ai/mlc-llm): compiler/runtime with Android Adreno/Mali OpenCL, Vulkan, Apple Metal, WebGPU and WASM support.
- [ExecuTorch](https://github.com/pytorch/executorch): Android AAR and C++ runtime; Android backends include XNNPACK CPU, Qualcomm AI Engine/QNN, Vulkan and MediaTek.
- [Qualcomm AI Engine Direct / QNN backend docs](https://docs.pytorch.org/executorch/stable/backends-qualcomm.html): delegate model operations to supported Qualcomm accelerators. Chipset and operator coverage must be checked.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): useful Android CPU/GPU reference and quantized model baseline.
- [ARM Compute Library](https://github.com/ARM-software/ComputeLibrary): low-level CPU/GPU operator reference.
- [KleidiAI](https://github.com/ARM-software/kleidiai): optimized ARM CPU kernels and dispatch reference.

## Initial mobile model selection

Start with [LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B) as the first serious candidate: 2.69B total parameters, 30 layers (22 short-convolution + 8 GQA), 131K advertised context. Liquid AI reports under 2.5 GB memory on an Apple M5 Max, but this does not establish memory use or speed on the Snapdragon 6 Gen 3. Compare it against smaller LFM2.5 family models and a small conventional dense model. The 24B-A2B model remains an experimental stretch target, not the initial phone default.

## Staged plan

1. Build ARM64 CPU reference and feature dispatch (NEON; optional dot-product/i8mm/SVE where supported).
2. Run a small LFM2.5-family model on Android using a known runtime as oracle.
3. Port only the highest-value CPU operators into llm.asm after profiling.
4. Package native Android library/CLI and a minimal service interface.
5. Evaluate Adreno Vulkan/OpenCL through MLC or a standalone prototype.
6. Evaluate QNN/Hexagon on exact SM6475, checking supported op list, quantization, dynamic shapes and recurrent state.
7. Add thermal, battery, background lifecycle and sustained-throughput benchmarks.
8. Investigate 24B expert streaming only after small-model performance and storage I/O are measured.

## Phone-specific constraints

- 8 GB physical RAM is the hard starting budget; Android OS and other applications consume part of it.
- "8 GB virtual RAM" is swap/compression-backed memory, not equivalent to DRAM bandwidth/latency.
- 24B Q4/QAD artifacts can exceed available memory and may require storage-backed expert paging; random reads can dominate decode.
- A model that loads once may still throttle or be killed under sustained heat/memory pressure.
- Model file size, installed footprint, peak RSS, GPU/NPU memory, KV/recurrent state, working set and page-cache use must be reported separately.

## Mobile benchmark protocol

- Exact device/SoC/firmware/Android build and runtime revision.
- Physical memory available at launch; process RSS and peak RSS.
- Model file size and install size.
- Cold load and warm load time.
- Prompt/prefill throughput and single-stream decode.
- TTFT and p50/p95 inter-token latency.
- Accelerator delegate coverage and fallback operator count.
- Battery drain, power mode, temperature and sustained 10/30-minute performance.
- Screen-on/off and foreground/background behavior.
- Correctness against CPU reference and task-quality evaluation.

## Initial recommendation

Do not market LFM2.5-24B-A2B as the default model for the Moto G Stylus. Start with the smallest LFM2.5-family model that fits comfortably, measure it, then move upward. The 24B model is an experimental partial-residency/storage-backed target. ARM64 CPU support is the first milestone; NPU acceleration is a separately validated backend.
