# P0 source, hardware, model and baseline report — 2026-12-04

**Task:** P0.1–P0.18, with evidence-based blocked statuses where gates could not pass.
**Repository:** `aliasfoxkde/llm.asm`, branch `planning/inkling-cpu-quant-hybrid-autotune`.
**Evidence root:** [`evidence/`](evidence/); all measurements below are date-stamped artifacts.
**Scope:** passive inventory, CPU builds/tests, model metadata inspection and one CPU-only architecture test. No kernel rewrites, hybrid scheduling, or GPU stress tests were performed.

## 1. Repository lineage

The task branch was first observed from a clean local `main` checkout at `ca4d36452746ece93020df7256be7eedf002584a`; it was switched to the requested branch. The remote task branch advanced while inventory was underway, so it was fetched and fast-forwarded with no local tracked edits. The resulting baseline is `520a531b57537cefbc41c352c49edc10a0329147` (parent `ca4d36452746ece93020df7256be7eedf002584a`). Current origin remains `https://github.com/aliasfoxkde/llm.asm.git`; `upstream` is `https://github.com/alesha-pro/llm.asm.git`; `ptx` is `https://github.com/ryasrk/llm.asm.git`. The initial `upstream` remote incorrectly pointed at PTX and was corrected by renaming that remote to `ptx` and adding the intended `upstream`.

Pinned heads at inventory: upstream `2e5203d79786854dc5388ff23b22050958cd31f4`, PTX `21722c5b55a20e9c4af3b636289b1982027a2d43`, origin main/PTX `21722c5b55a20e9c4af3b636289b1982027a2d43`, task branch `520a531b57537cefbc41c352c49edc10a0329147`. `ptx/main` is an ancestor of the task branch. The upstream/PTX merge base is `677cd6c893ae884842c21d3776f44d4b0663148d`. The PTX branch adds 36 files relative to upstream (40,327 insertions, 43 deletions); ten paths overlap upstream edits and require selective review before any port: `.github/workflows/ci.yml`, `01-qwen3-inference/README.md`, `01-qwen3-inference/main.asm`, `Makefile`, `README.md`, `scripts/export_weights.py`, `shared/constants.inc`, `shared/math.asm`, `shared/tokenizer.asm`, `shared/transformer.asm`. PTX adds the GPU execution path, PTX kernels, serving path and associated tests/scripts. The task branch’s observed descendants are documentation/planning changes. No source merge or implementation port was attempted.

| Component/path group | Classification at pinned comparison | Porting note |
|---|---|---|
| Shared x86 inference core and Qwen3 host path | Ancestor-derived, with upstream/PTX overlap in `main.asm`, `math.asm`, `constants.inc`, `tokenizer.asm`, `transformer.asm`, `Makefile`, `README.md`, exporter and CI | Compare semantics before selective port; retain explicit conflict review |
| `shared/gpu.asm`, `shared/kernels*.ptx`, `01-qwen3-inference/serve.asm`, PTX generation/tests and GPU scripts | PTX-specific additions relative to upstream | Candidate source for GPU work only after source and hardware gates |
| ARM/mobile, P0–P6 planning, AI workflows, local skills and evidence added after the task-branch base | Task-branch documentation descendants | Repository-local planning/evidence; no executable implementation delta from this work |
| Ten overlapping paths listed above | Conflicting/divergent relative to upstream | Require per-file selective review; do not wholesale merge either side |

Full remote, branch, tag and initial repository-state evidence is in [`2026-12-04-p0-repository-state.txt`](evidence/2026-12-04-p0-repository-state.txt). The ancestry and file delta are derived from Git object comparisons; the current commit links are [upstream](https://github.com/alesha-pro/llm.asm/commit/2e5203d79786854dc5388ff23b22050958cd31f4), [PTX](https://github.com/ryasrk/llm.asm/commit/21722c5b55a20e9c4af3b636289b1982027a2d43), and [task branch](https://github.com/aliasfoxkde/llm.asm/commit/520a531b57537cefbc41c352c49edc10a0329147).

## 2. Fedora manifest

Runtime observed facts: Fedora Linux 44, kernel `7.2.9-200.fc44.x86_64`; Intel Core i5-13600K, 6 P cores + 8 E cores, 20 threads, 32 online/allowed GiB-class RAM, one NUMA node; runtime flags include SSE4.2, AVX, FMA, AVX2, AVX-VNNI, BMI1/2. CPUs 0–11 form six SMT P cores (maximum 5.1 GHz) and CPUs 12–19 are eight E cores (maximum 3.9 GHz). GCC 16.2.1, NASM 3.02, GNU ld 2.46.1, make 4.4.1, Python 3.14.8, NumPy 2.4.6, tokenizers 0.23.2. `numactl` is missing; unprivileged DMI access is denied.

RTX 5060 Ti is PCI `10de:2d04`, PNY subsystem `196e:1440`, CC 12.0, 16,311 MiB, driver 615.71.09; CUDA Driver API initializes (`cuInit=0`, reported API 13040). Current link was Gen4 x8. Sysfs reports Gen5 x16 capability, while `nvidia-smi` reports Gen4 x16 maximum; preserve this telemetry discrepancy for later platform investigation. BAR1: 16,384 MiB total, 38 MiB used. Passive samples found the GPU at 100% utilization, 15,011–15,269 MiB allocated and 57–63 °C; a sampled power reading was 66.39 W and the configured power limit 180 W. Unrelated `llama-server` and `basalt` processes were present; the repository GPU lock file was absent. No project GPU runtime test was started. The `nvidia-smi -q -d PCI` selector was rejected by this build; PCIe current/max and BAR1 were captured through supported query fields, sysfs and `-q -d MEMORY` instead.

See the [machine-readable Fedora manifest](evidence/2026-12-04-fedora-manifest.json), [raw discovery](evidence/2026-12-04-fedora-p0-discovery.txt), [CPU topology](evidence/2026-12-04-fedora-p0-cpu-topology.txt) and [PCIe/BAR1 capture](evidence/2026-12-04-fedora-p0-pcie-memory.txt).

## 3. T5500 manifest and safety gate

Runtime observed facts: Ubuntu 24.04.5, kernel `6.8.0-151-generic`; one Intel Xeon X5675 socket, 6 cores/12 threads, stepping 2, SSE4.2 and no AVX; OS reports 101,246,812,160 bytes and `numactl` reports 96,556 MiB on node 0. A follow-up read-only DMI query identified six 16 GB DDR3 registered ECC DIMMs at 1066 MT/s (96 GB total); serial numbers and asset tags were omitted from retained evidence. GCC 13.3.0, ld 2.42, make 4.3, Python 3.12.3, numactl 2.0.18 and Python `gguf` 0.19.0 are present; NASM is missing. The initial capture found an NVML/library mismatch; the later passive refresh found `nvidia-smi` working with NVML and loaded module both at 580.196.07. CUDA Driver API initializes, reports two CC 7.0 devices and positive peer capability in both directions.

Both CUDA devices are identified by PCI and kernel driver output as V100-SXM2-16GB (PCI `10de:1db1`), not PCIe add-in cards. The PCIe path negotiates Gen2 x16, with Gen3 x16 maximum. A read-only refresh records per-device UUIDs, 16 GiB BAR1 apertures and 2 MiB BAR1 use, with both NVLink link sets reported inactive and a PHB path between GPUs. The current idle sample showed 0% utilization and 0 MiB allocated per GPU, with a configured 150 W power limit. This setting does not establish safe board/carrier power or cooling. Dell’s T5500 documentation describes Gen2 graphics slots up to 150 W; NVIDIA identifies V100 SXM2 as a 300 W module. The actual carrier, cabling, PSU, slot wiring, cooling and chassis integration have not been physically verified. **Safety gate blocked:** no V100 stress/runtime testing and no power/cabling changes are permitted by this plan until the exact platform integration is physically established.

See the [updated T5500 manifest](evidence/2026-12-04-t5500-manifest.json), [original discovery output](evidence/2026-12-04-t5500-p0-discovery.txt), [sanitized passive follow-up](evidence/2026-12-04-t5500-p0-followup-inventory.txt), and [topology refresh](evidence/2026-12-04-t5500-p0-topology-refresh.txt). The [initial NVML mismatch log](evidence/2026-12-04-t5500-p0-gpu-query.txt) is retained as historical evidence. References: [Dell Precision T5500 specification](https://i.dell.com/sites/doccontent/shared-content/data-sheets/en/Documents/dell_precision_t5500_specsheet.pdf), [NVIDIA V100 platform power table](https://www.nvidia.com/en-gb/deep-learning-ai/solutions/inference-platform/hpc/).

## 4. Build and test baseline

On Fedora, the unchanged CPU inference target built successfully; binary SHA-256 `d1481dad6cb33e397c438d8d5ccdbf6b079b63a66ae852a9c86f9cd52bb09207`. The unchanged GPU executable also linked successfully; SHA-256 `b76a766264b3b5824c048a39eae05e311023eb770e246f1aba09d7f8755e34c6`. These are build checks, not GPU execution evidence. The normal Linux user-process CLI reports its usage without requiring bare-metal boot; the source README documents `make inference` and a model `.asmbin` run. Fedora has no target Inkling checkpoint and scratch lacks the default Qwen `.asmbin` model.

`python3 scripts/test_math.py build/p0-20261204/test_math` passed all pure-assembly math/SIMD kernel checks. The CPU-only architecture suite passed all seven variants against the pinned Qwen3 tokenizer fixture (cosine similarity 0.999855–0.999912, each top-1 check passed). The first run with an incompatible small GGUF tokenizer metadata failed in fixture setup and is retained as a diagnostic. Existing regression and server-response scripts were attempted but their required `.asmbin` fixtures are absent. The PTX test is explicitly GPU-executing, so it was not run while the RTX was busy. See the [test evidence index](evidence/2026-12-04-fedora-p0-cpu-tests.txt), [math test](evidence/2026-12-04-fedora-p0-cpu-test-math.txt), [architecture run](evidence/2026-12-04-fedora-p0-cpu-arch-test-retry.txt), [build logs](evidence/2026-12-04-fedora-p0-cpu-build.txt) and [GPU build log](evidence/2026-12-04-fedora-p0-gpu-build.txt).

On T5500, the separate `llama.cpp` CPU-only metadata/load check with `-ngl 0 --no-warmup` failed promptly because its version does not support GGUF architecture `inkling2_loop`. It did not initialize or load a GPU. No NASM is installed, so this repository’s CPU build cannot be reproduced there without tool installation. See [the parser check](evidence/2026-12-04-t5500-llama-cpu-parser-check.txt).

## 5. Model, adapter and lookup inventory

The pinned source model is `thinkingmachines/Inkling-2-Mini` revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (Apache-2.0). Its configuration reports 24 layers, loop layers 6–18 with three passes, hidden size 2304, 24 attention heads / 8 KV heads at dimension 128, 128 experts with sigmoid top-8 routing and no shared experts, vocabulary 201,024 (200,058 unpadded), and 1,048,576 context. Attention uses five 1,024-token local layers then one full attention layer, repeated four times. The first six layers run once, three shared-weight passes over layers 6–17 restart from the pre-loop state while consuming prior-pass messages, and the final six layers run once. Each pass has distinct KV and convolution-state cache; output logits have soft cap 30. It is multimodal with a 23-layer vision config. The pinned tokenizer and chat template hashes are in the [model manifest](evidence/2026-12-04-inkling-model-manifest.json). Model-card summary describes 26.4B total and 5.4B effective active parameters. The local IQ3_XS GGUF at T5500 is 11,644,899,392 bytes, SHA-256 `009d1173f575b06d6d30d73c25c2021cc1388fef9500fb3f0bc690b1e2902986`; its exact publishing revision is unknown and it is not listed at the pinned ISTA repo revision.

Pi adapter source is `harness-hub/Inkling-2-Mini-pi-adapted` revision `4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c` (Apache-2.0), LoRA rank 32, alpha 64, scaling 2, targeting q/k/v/o projections. A 1 MiB range request retrieved the safetensors header only: 192 F32 tensors, 24 layers × four module pairs. The complete header tensor inventory is recorded without downloading adapter weight bodies. No base checkpoint or Pi adapter weights are installed on either target, so adapter runtime compatibility/loadability is not verified. The separate Pi-adapted GGUF repository is also pinned; neither its F16 LoRA GGUF nor merged Q8 file is locally present.

The inspected local GGUF contains no tensor names indicating trained Engram/PLE tables; the model config provides no such table asset. A repository source search found no existing runtime prompt-lookup cache implementation in this codebase, so it must be treated as a separate future runtime feature rather than an asset of this checkpoint. The separate ~504 MB `dspark-Inkling-2-Mini-Q8_0.gguf` is DFlash/DsparK-related state and must not be classified as a Pi adapter or PLE table. See the [complete tensor inventory](evidence/2026-12-04-t5500-inkling-iq3xs-tensors.json), [adapter tensor header inventory](evidence/2026-12-04-inkling-pi-vllm-adapter-tensors.json) and [local files](evidence/2026-12-04-t5500-inkling-files.txt). Source references: [Thinking Machines official model card](https://thinkingmachines.ai/model-card/inkling-2-mini/), [pinned Hugging Face model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [NVIDIA NeMo architecture/config reference](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini), [Pi adapter card](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted), [Pi adapter GGUF](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF), [ISTA GSQ/RCO GGUFs](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF).

## 6. Capability and gate decision

| Capability | State | Evidence / condition |
|---|---|---|
| Fedora CPU build and SIMD baseline | Supported for current Qwen3 Q8 path | Build/math, 16 server tests, four goldens, 27 snapshots and loader robustness pass; see the [P0.11 follow-up](2026-12-04-p0-11-qwen3-cpu-baseline.md) |
| Fedora RTX binary build | Built, runtime unverified | GPU occupied and shared lock absent; retry only when idle under lock |
| T5500 optimized CPU inference | Unsupported by optimized binary | X5675 lacks AVX/AVX2; optimized startup rejects before model load. Separate SAFE_CPU Qwen3 Q8 execution is validated; see P1.5e2 report |
| T5500 V100 execution/stress | Blocked | SXM2 physical integration and 300 W power/cooling mismatch unresolved; refreshed NVML telemetry does not clear the physical safety gate |
| Local IQ3_XS GGUF load in llama.cpp build | Unsupported in installed build | `inkling2_loop` unknown architecture; this says nothing about other runtime versions |
| Exact local GGUF provenance | Unknown | Local IQ3_XS is absent from pinned publishing revision |
| Pi adapter inference | Unverified | Pinned metadata and header recorded, but exact base/adapter assets absent |
| Engram/PLE checkpoint tables | Not present in inspected GGUF | Tensor inventory showed no candidate table tensors; prompt lookup remains runtime-only |

## 7. P0 disposition and next task

P0.1–P0.6, P0.8–P0.9, P0.12–P0.18 are evidence-complete. P0.7 remains blocked on physical V100 integration; P0.10 on an idle RTX and shared lock; P0.11 on complete Inkling/GPU target coverage. P0.18 remains accepted because each unresolved prerequisite has a concrete unblock condition. **Follow-up correction, 2026-12-04:** P0.11 fixture resolution established a pinned Fedora Qwen3 CPU baseline and fixed silent zero-check snapshot reporting; P1.5e2 later added actual T5500 SAFE_CPU Qwen3 evidence. The refreshed passive T5500 inventory closed P0.8 telemetry capture, and the generic C API cross-check closed P0.13 tensor metadata comparison. Neither result validates Inkling model loading or clears V100 physical safety. See [P0.11 follow-up](2026-12-04-p0-11-qwen3-cpu-baseline.md), [P1.5e2 baseline](2026-12-04-p1-5e2-t5500-baseline.md), [topology refresh](evidence/2026-12-04-t5500-p0-topology-refresh.txt) and [P0.13 cross-check](evidence/2026-12-04-p0-13-gguf-crosscheck-summary.txt). No GPU kernel rewrite or hybrid scheduling task is unblocked by this report.

## Client and skill validation

The active client was Codex CLI `0.149.0`. `codex debug prompt-input 'Minimal DOC.6 check'` included all four repo skill paths in its model-visible skill catalog. The diagnostic did not include the repository root `AGENTS.md` text as automatically injected context. This run explicitly read that file and all user-listed documentation before proceeding; automatic root-file loading is therefore not claimed. The MCP route was `none`; no route-specific server was needed. `hardware-inventory`, `task-execution`, `docs-maintenance` and `benchmarking` skill files were read; the first three procedures were applied to the inventory and documentation work, while benchmarking guidance was consulted but no performance benchmark was started. This result is specific to Codex CLI 0.149.0 and does not generalize to other clients.

## Work record

- **Date/time:** 2026-12-04 (America/Chicago)
- **Task IDs:** P0.1–P0.18; DOC.6–DOC.9
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `ca4d36452746ece93020df7256be7eedf002584a` (clean `main` before branch switch)
- **Baseline commit:** `520a531b57537cefbc41c352c49edc10a0329147` (fast-forwarded task branch)
- **End commit:** see commit containing this record
- **Agent/runtime:** Codex CLI 0.149.0; model identifier unavailable
- **Skills:** `.agents/skills/task-execution/SKILL.md`, `hardware-inventory/SKILL.md`, `docs-maintenance/SKILL.md`, `benchmarking/SKILL.md` read; first three applied, benchmarking guidance consulted without benchmark execution
- **Tools:** `git`, `rg`, shell, SSH to `fedora` and `t5500`, `codex debug prompt-input`, `codex-profile list`, GCC/NASM/ld/make, Python/NumPy, CUDA Driver API queries, `nvidia-smi`, `lspci`, `numactl`, Python `gguf`, Hugging Face immutable model APIs/range request, llama.cpp CPU-only parser attempt
- **Scope:** source and hardware inventory; model/adapter metadata; safe CPU build/test baselines; DOC client/skill/tool validation
- **Files/artifacts:** this report; `docs/history/evidence/2026-12-04-*`; P0 and DOC checklists; skills registry; tools inventory
- **Tests:** Fedora CPU build passed; GPU executable link passed; Fedora pure-assembly math suite and all seven CPU architecture variants passed; regression/server tests blocked by missing `.asmbin`; PTX not run because GPU test launches kernels and GPU lock/idle gate failed; T5500 llama.cpp parse failed on unsupported architecture; no model inference or performance tests
- **Measurements:** see Fedora, T5500, model and tensor JSON manifests linked above
- **Decisions:** physical T5500 gate remains blocked; no GPU runtime tests, kernel rewrites or hybrid scheduling before prerequisite gates
- **Evidence class:** hardware/build/test facts runtime-observed; model and adapter metadata source-verified; missing local artifacts and permissions runtime-observed; unknown local GGUF publisher explicitly unknown
- **Limitations/blockers:** as listed in P0.6–P0.13 and capability matrix
- **Next task:** P1.12 — per-tensor Q4_0/Q8 model integration; Inkling, GPU, physical-safety and parser blockers remain gated
