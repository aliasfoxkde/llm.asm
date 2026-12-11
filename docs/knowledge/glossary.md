# Glossary

| Term | Meaning in this project |
|---|---|
| ISA | CPU instruction-set architecture, such as SSE4.2 or AVX2. Runtime dispatch must ensure the selected code is executable on the detected CPU and OS state. |
| P-core / E-core | Performance and efficiency CPU cores in Intel hybrid designs. Their throughput and scheduling behavior differ. |
| Compute capability (CC) | NVIDIA GPU architecture capability version, used to determine supported device instructions/features. RTX 5060 Ti is CC12.0; V100 is CC7.0. |
| PTX | NVIDIA's virtual GPU instruction set. Driver JIT compiles PTX for the installed GPU, but cannot invent unsupported hardware instructions. |
| CUDA Driver API | Low-level NVIDIA driver interface (for example, libcuda.so.1) used by this fork; distinct from requiring the CUDA runtime/toolkit. |
| VRAM | Memory local to a GPU. Each GPU has its own allocation space unless a supported explicit peer or shared-memory mechanism is used. |
| Pinned/page-locked host memory | System RAM pages registered/locked for GPU transfer or mapped access. Pinning consumes a constrained host resource and should be bounded. |
| Mapped host memory | Host allocation accessible to a GPU through a device mapping. Access crosses the host-device interconnect and is not equivalent to VRAM. |
| PLE / Engram table | Model-trained n-gram/lookup embedding data used by some model architectures. Inspect the exact checkpoint; do not conflate it with prompt-lookup speculative decoding. |
| Prompt lookup / n-gram speculation | Runtime mechanism that proposes continuation tokens from repeated prompt/context n-grams. This is distinct from model-trained PLE/Engram parameters. |
| DFlash2 | Speculative decoding mechanism/model state; draft weights and state are not the same thing as a PLE lookup table. |
| Expert residency | Where MoE expert weights currently live: GPU-local VRAM, host RAM, or cold storage. |
| Expert dispatch | Scheduling selected expert computation. The CPU may dispatch a kernel that uses a GPU-resident expert without loading weights back to host. |
| CPU expert execution | CPU actually computes expert operations; weights must be host-accessible. |
| Canonical backing | One authoritative immutable host/file-backed representation from which CPU and GPU mappings or transfer buffers derive. |
| Staging buffer | Bounded temporary memory used to gather or transfer a subset of data to a device. |
| P2P | GPU-to-GPU peer-to-peer access/transfer. Must be discovered and verified in both directions. |
| NVLink | NVIDIA high-speed GPU interconnect available only on supported board/platform combinations; never infer from product family alone. |
| TTFT | Time to first token, measured from request start to first generated token. |
| Aggregate throughput | Completed generated tokens across all active sequences divided by total wall-clock time. |
| Pareto frontier | Set of configurations where no candidate is strictly better on all selected objectives (quality, throughput, latency, memory, reliability). |
| Evidence class | Label distinguishing source-verified, runtime-observed, test-verified, measured, user-provided, assumption, hypothesis and unknown. |
| Atomic task | Smallest independently actionable task with a stable ID, prerequisites, expected output and acceptance criteria. |
