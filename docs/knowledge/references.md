# Primary reference index

Links are grouped by implementation domain. Pin exact commit, release or document revision in the research/task record when used for a decision.

## Source repositories

- [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) — architectural upstream.
- [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm) — PTX CUDA implementation reference.
- [aliasfoxkde/llm.asm](https://github.com/aliasfoxkde/llm.asm) — working fork.
- [ggml-org/llama.cpp Q4_0 reference](https://github.com/ggml-org/llama.cpp/tree/7a7142b20f012d06e9a351e3ab0bc9b6553b9475) — P1.7 pinned source for Q4_0 block layout and reference quantization; see [local format research](../research/2026-12-04-q4-0-upstream-format.md).

## CPU and hardware

- [Intel Core i5-13600K specifications](https://www.intel.com/content/www/us/en/products/sku/230493/intel-core-i513600k-processor-24m-cache-up-to-5-10-ghz/specifications.html)
- [Intel Xeon X5675 specifications](https://www.intel.com/content/www/us/en/products/sku/52577/intel-xeon-processor-x5675-12m-cache-3-06-ghz-6-40-gts-intel-qpi/specifications.html)
- [Dell Precision T5500 specification](https://i.dell.com/sites/csdocuments/Shared-Content_data-Sheets_Documents/en/aa/dell_precision_t5500_specsheet.pdf)
- [NVIDIA Tesla V100 PCIe 16GB product brief](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/Tesla-V100-PCIe-Product-Brief.pdf)
- [NVIDIA CUDA GPU compute capability](https://developer.nvidia.com/cuda/gpus)
- [NVIDIA legacy GPU compute capability](https://developer.nvidia.com/cuda/gpus/legacy)

## CUDA and memory

- [CUDA memory management](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html)
- [CUDA multi-GPU systems](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html)

## Model architecture

- [NVIDIA NeMo Qwen3.8-Flash-Next Engram/PLE](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/qwen3_8_flash_next/engram)

## ARM64, Android and mobile inference

- [Qualcomm Snapdragon 6 Gen 3](https://www.qualcomm.com/smartphones/products/6-series/snapdragon-6-gen-3-mobile-platform) — platform CPU/GPU/Hexagon capabilities; exact handset still requires inspection.
- [ExecuTorch Android integration](https://docs.pytorch.org/executorch/stable/using-executorch-android.html) — Android AAR, arm64-v8a and CPU/Vulkan/Qualcomm backend options.
- [ExecuTorch Android backends](https://docs.pytorch.org/executorch/stable/android-backends.html)
- [ExecuTorch Qualcomm AI Engine backend](https://docs.pytorch.org/executorch/stable/backends-qualcomm.html) — QNN integration and chipset support caveats.
- [Android background execution limits](https://developer.android.com/about/versions/oreo/background.html)
- [Android background optimization](https://developer.android.com/topic/performance/background-optimization)
- [Android Doze and App Standby](https://developer.android.com/training/monitoring-device-state/doze-standby)

## Reference hygiene

A link is an entry point, not proof of local capability. Research records must identify source revision/date and the statement supported. Match vendor-family specifications to the actual board/SKU installed.
