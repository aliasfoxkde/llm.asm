# Heterogeneous memory, expert residency, and two-system hardware architecture

**Date:** 2026-12-03  
**Status:** Proposed architecture and validation requirements; no support is implied until implementation and tests pass.

## 1. Design rule

Treat CPU RAM, each GPU's VRAM, and NVMe as distinct physical tiers behind one logical residency manager. Do not model them as a single coherent pool with uniform latency or bandwidth.

The manager tracks:
- canonical backing location and byte range;
- replicas and per-device mappings;
- format, alignment, mutability, and lifetime;
- pinning / registration state;
- last use, frequency, in-flight references, and eviction eligibility;
- transfer route, bytes, latency, and ownership;
- synchronization and error state.

A CPU worker may schedule a GPU kernel that reads an expert already resident in that GPU's VRAM. In that case the CPU does not need a host copy of the expert weights. The GPU executes the math. A CPU worker cannot perform ordinary SIMD matrix operations directly on weights that exist only in VRAM; CPU execution requires a host-accessible copy or a separate host-resident expert.

## 2. Target hardware matrix

The following is the user-provided target inventory, combined with vendor-published architectural facts. Runtime inventory must override these assumptions where it differs.

| System | CPU | CPU ISA baseline | GPU | GPU compute capability | Host RAM | Main purpose |
|---|---|---|---|---|---:|---|
| Fedora workstation | Intel Core i5-13600K, 6 P-cores + 8 E-cores, 20 threads | AVX2 listed by Intel; detect at runtime | GeForce RTX 5060 Ti 16GB | 12.0 | 32GB | Modern CPU/GPU baseline, AVX2 quantization, Blackwell-era PTX path, latency and concurrency |
| Dell Precision T5500 | Intel Xeon X5675 | SSE4.2 listed by Intel; no AVX2 path may be assumed | 2× Tesla V100 16GB (exact PCIe/SXM SKU must be verified) | 7.0 each | 96GB reported; verify DIMM/BIOS/OS inventory | Legacy CPU fallback, Volta kernel path, multi-GPU, host-memory capacity, PCIe and P2P limits |

### Verified constraints and required checks

- Intel lists AVX2 for the i5-13600K. Build and dispatch must still check actual runtime CPU flags and OS-enabled vector state.
- Intel lists SSE4.2 for the Xeon X5675. Do not compile the entire CPU executable for AVX2 and assume this host can run it. Provide a safe baseline plus runtime-dispatched ISA-specific kernels.
- NVIDIA lists the RTX 5060 Ti at compute capability 12.0 and the V100 at 7.0.
- The current PTX fork's GPU guide requires compute capability 8.0+. The existing GPU binary therefore must be treated as unsupported on V100 until a deliberately implemented and tested Volta path exists. Driver JIT compatibility alone is not sufficient evidence.
- Dell's T5500 specification describes two PCIe Gen2 x16 graphics slots rated for graphics cards up to 150W. NVIDIA's V100 PCIe 16GB product brief specifies PCIe Gen3 x16 and 250W board power. Confirm exact card SKU, slot wiring/link speed, auxiliary power, PSU, cabling, airflow, temperatures, and chassis clearance. Do not run dual-card stress tests until the physical power/cooling configuration is verified.
- The user reports 96GB RAM in the T5500. Dell's published platform documents show lower official configurations; treat 96GB as installed/reported rather than a validated platform maximum. Verify with BIOS, `dmidecode`, and the OS.
- Do not assume the V100 cards support NVLink just because V100 as a product family has NVLink variants. Inspect the actual board SKU, bridges, and topology.

Primary specifications:
- [Intel Core i5-13600K](https://www.intel.com/content/www/us/en/products/sku/230493/intel-core-i513600k-processor-24m-cache-up-to-5-10-ghz/specifications.html)
- [Intel Xeon X5675](https://www.intel.com/content/www/us/en/products/sku/52577/intel-xeon-processor-x5675-12m-cache-3-06-ghz-6-40-gts-intel-qpi/specifications.html)
- [NVIDIA CUDA GPU compute capability](https://developer.nvidia.com/cuda/gpus) and [legacy GPU compute capability](https://developer.nvidia.com/cuda/gpus/legacy)
- [Dell Precision T5500 specification](https://i.dell.com/sites/csdocuments/Shared-Content_data-Sheets_Documents/en/aa/dell_precision_t5500_specsheet.pdf)
- [NVIDIA Tesla V100 PCIe 16GB product brief](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/Tesla-V100-PCIe-Product-Brief.pdf)

## 3. Repository lineage and source strategy

Current repository lineage is:

`alesha-pro/llm.asm` (architectural upstream)  
→ `ryasrk/llm.asm` (downstream fork adding hand-written PTX CUDA backend and server)  
→ `aliasfoxkde/llm.asm` (user's current working fork).

Recommended remotes in the existing clone:

```bash
git remote -v
git remote add upstream https://github.com/alesha-pro/llm.asm.git
git remote add ptx https://github.com/ryasrk/llm.asm.git
git fetch upstream --tags
git fetch ptx --tags
```

Keep `origin` pointed at `aliasfoxkde/llm.asm`. If `upstream` already points to `ryasrk`, rename that remote to `ptx` before adding the official upstream. Do not blindly merge the entire PTX fork into newer upstream.

For new architectural work:
1. Start from a pinned upstream commit after recording the current upstream and PTX SHAs.
2. Compare the upstream CPU/model-format changes with the PTX fork.
3. Port GPU functionality as isolated commits or patches: CUDA Driver API setup, device discovery, PTX kernels, host launch path, test harness, and server pieces only where still applicable.
4. Preserve provenance and license headers. Record source commit and local adaptation for every imported component.
5. Test each port against upstream CPU reference and existing GPU regressions before combining it with other changes.

Adding a Git remote does not change GitHub's displayed fork parent. The current repo's GitHub fork relationship remains rooted in the PTX fork. Do not rename, detach, or recreate repositories as part of the first implementation phase. Reassess a clean direct GitHub fork of `alesha-pro/llm.asm` only after the P0 inventory shows how much user-specific work must be migrated. Protect the current branch and all planning history.

## 4. Memory model and expert execution

### 4.1 Expert residency

Use explicit placement tiers:

| Tier | Backing | Execution/access |
|---|---|---|
| Hot | GPU-local VRAM | GPU kernels execute without moving weights |
| Warm | Host RAM, optionally pinned/registered | CPU can execute; GPU can stage or access mapped pages |
| Cold | NVMe or file-backed mapping | Fault/page into RAM, then stage or execute |

The scheduler may dispatch work to an expert already in GPU VRAM without copying the expert to host memory: CPU selects and launches the GPU operation, while the GPU reads its local weights. If the CPU itself must compute that expert, weights must be made host-accessible. CPU and GPU may concurrently execute different experts when their outputs can be merged correctly and when routing, transfer, and synchronization cost is lower than the saved GPU time.

The initial implementation must prefer:
1. GPU-local execution for GPU-resident experts;
2. CPU execution for experts already in host RAM;
3. optional bounded staging of cold experts;
4. concurrent CPU/GPU expert execution only after measuring end-to-end benefit.

Do not build a design that copies every expert between RAM and VRAM per token. Track in-flight references so an expert cannot be evicted while a kernel is using it.

### 4.2 Shared host-resident n-gram / PLE table

For an immutable lookup table (for example, the raw-token n-gram/Engram PLE embedding table used by Qwen3.8-Flash-Next), use one canonical host-side backing object:
- preferably a read-only file-backed mapping or an equivalent immutable store;
- CPU reads directly from the canonical mapping;
- each CUDA device receives its own mapped device pointer for the same registered host pages, or receives gathered rows through explicit asynchronous copies;
- the table is not duplicated in full for every GPU;
- only bounded windows/buffers are pinned; do not attempt to pin a huge entire table without measuring OS and driver limits.

CUDA supports page-locked host memory for asynchronous copies and mapped access from all GPUs in a system. This is shared host backing, not shared VRAM: accesses from a GPU to mapped host pages cross the CPU–GPU interconnect and have higher latency and lower bandwidth than device-local memory. Random GPU reads can therefore be expensive.

Preferred access policy:
1. Keep a canonical read-only mmap/page-cache source on host storage.
2. Compute hashes / row indices on CPU or GPU based on the model's actual lookup algorithm.
3. Gather needed rows into bounded, aligned, pinned staging batches.
4. Transfer batches asynchronously to each consuming GPU.
5. Maintain a small frequency-aware per-GPU VRAM row cache for repeated lookups.
6. Permit direct mapped-host reads as a measured alternative for sparse access, not the universal default.
7. Share immutable host backing and metadata across all workers; each GPU still has its own mapping, copy queue, local cache and synchronization state.

For mutation or online training, this design needs explicit write ownership, atomics or reduction, and synchronization. Initial inference target is read-only.

The model-specific inventory must establish whether the target's table is an Engram/PLE table, another n-gram cache, or a separate speculative prompt-lookup structure. Do not conflate:
- a model-trained PLE/Engram embedding table;
- a runtime prompt n-gram cache / prompt lookup decoding mechanism;
- DFlash2 draft-model weights and KV state.

Record the exact checkpoint revision, tensor names, shapes, dtypes, table bytes, row hashing algorithm, lookup frequency, and whether all layers share one table or use separate tables. Do not hardcode size assumptions from a different checkpoint.

CUDA reference: [Page-locked and mapped host memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html).

## 5. Discovery contract

At startup and in diagnostic output, collect:

### CPU
- vendor/family/model/stepping, socket count, physical/logical cores;
- hybrid core topology (P/E core classification where available);
- runtime ISA flags and OS-enabled vector state;
- NUMA nodes, memory channels where available, allowed CPUs, cpuset/cgroup quotas;
- memory total/available, page size, huge-page state.

### GPU and interconnect
- GPU model, PCI vendor/device ID, compute capability, SM count, VRAM;
- driver version, PTX ISA/runtime features, supported kernel feature set;
- PCI bus ID, negotiated PCIe generation and width, BAR1 aperture;
- GPU-to-GPU peer access for each ordered pair;
- NVLink presence and link status where supported;
- unified addressing, mapped host memory support and registration limits;
- free/total VRAM, temperature, clocks, power limit, utilization.

### Platform
- OS/kernel, compiler/toolchain, NASM/binutils, library/driver versions;
- actual system RAM and swap, storage device and throughput;
- CPU/GPU topology and power/thermal constraints.

Discovery results are evidence for scheduling. Do not infer capability only from marketing model names.

## 6. Required benchmarks

Run the same pinned model, adapter, tokenizer, prompt set, context, output length, sampling, and quality checks on both systems, subject to each system's supported backend.

1. CPU scalar/reference and optimized ISA variants: one thread, physical-core scaling, logical-thread scaling, P-core/E-core-aware scheduling on the i5, and SSE4.2 baseline on X5675.
2. CPU Q8 and Q4 formats: same tensor inventory, batch, contexts, and accuracy gate.
3. RTX 5060 Ti existing GPU path: supported current Q8/ternary baselines, then isolated new kernel formats.
4. V100 Volta path: kernel microtests first, then full model only after CC7.0 compatibility is proven.
5. Dual V100: single-card vs dual-card; independent requests, layer/tensor parallel only if implemented; P2P on/off; PCIe transfer and synchronization timing.
6. Shared table: direct mapped-host random reads vs CPU gather + batched H2D vs per-GPU cached rows; vary row locality, batch size, hit rate, and concurrency.
7. Expert placement: all-GPU, all-CPU, GPU-hot/host-warm, cold NVMe paging, CPU/GPU concurrent expert workers.
8. End-to-end: one sequence and multi-sequence workloads; report per-session and aggregate throughput, TTFT, p95/p99 latency, memory, PCIe traffic, and correctness.

A hybrid or shared-table policy is accepted only when it improves a defined end-to-end workload over the best single-backend baseline without a quality, reliability, or memory regression.

## 7. Implementation guardrails

- Keep a deterministic CPU reference implementation.
- Runtime dispatch must never enter an unsupported ISA or GPU path.
- Preserve existing RTX 5060 Ti Q8/ternary paths as regression controls.
- Treat V100 support as a separate CC7.0 target; don't weaken the RTX path's minimum requirement globally.
- Use per-device queues, per-device VRAM caches, bounded pinned buffers, explicit fences, and transfer-byte accounting.
- Prefer read-only mappings for model tables. Pin only bounded windows.
- CPU may schedule a GPU-resident expert without a host copy, but CPU compute requires host-resident weights.
- Experimental CPU/GPU splitting remains opt-in until multiple repeatable end-to-end wins are captured.
- Do not claim model support until the exact architecture, tensor inventory, adapter, and quality tests pass.
