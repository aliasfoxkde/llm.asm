# llm.asm

**A low-level x86-64 inference engine with a hand-written NVIDIA PTX GPU backend.**

This repository is a downstream working fork with code lineage through [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm), based on the architectural upstream [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). This fork adds NVIDIA GPU execution and an OpenAI-compatible server. The upstream and PTX source roles are documented in [docs/README.md](docs/README.md).

## Getting started

See the [GPU guide](01-qwen3-inference/GPU.md) for prerequisites, build variants, model conversion, server usage, tests and limitations.

`git clone https://github.com/aliasfoxkde/llm.asm.git`

`cd llm.asm && make gpu && make gpu-test`

The currently documented PTX path requires NVIDIA compute capability 8.0 or newer. Check [FEATURES.md](docs/FEATURES.md) before assuming support for a particular CPU, GPU, model architecture or quantization. The V100/Volta and legacy X5675 CPU targets require additional validation and are not implied to work by the current GPU guide.

## Current status

The Qwen4-35B-A3B model is not supported by an `llm.asm` inference runtime. The pinned upstream CPU pilot completed (Qwen4 base 49/100, Pi-Agent adapter 49/100, Inkling 14/100), and the ISTA IQ3_XXS artifact passed a bounded full-offload smoke on T5500 GPU1 through upstream `llama.cpp`. Inkling was not run on GPU0. T5500 sustained/dual-GPU validation remains gated by unresolved physical and power evidence. See [task status](docs/TASKS.md), [feature matrix](docs/FEATURES.md), [roadmap](docs/ROADMAP.md), and the [current handoff](docs/memory/current-state.md).

## Navigation

| Label | Documentation | Description |
|---|---|---|
| **Features** | [Feature and support matrix](docs/FEATURES.md) | What is implemented, experimental, planned or unsupported |
| **Roadmap** | [Roadmap](docs/ROADMAP.md) | Milestones, priorities and project-level progress |
| **Tasks** | [Task index](docs/TASKS.md) | Current execution order and links to atomic phase checklists |
| **GPU reference** | [GPU guide](01-qwen3-inference/GPU.md) | Build, supported models, API, benchmarks and tests |
| **Runtime configuration** | [User guide](docs/user-guides/runtime-configuration.md) | Automatic, Optimal, Custom and Expert workflows and current support limits |
| **Benchmarks** | [Historical baselines](docs/knowledge/baselines.md) · [Benchmark protocol](docs/benchmarks/README.md) | Existing measurements and how new results must be captured |
| **Research** | [Research index](docs/research/README.md) | Source-backed technical investigations and open questions |
| **Planning** | [Planning index](docs/planning/README.md) | Architecture plans and decision log |
| **Agent instructions** | [AGENTS.md](AGENTS.md) · [Canonical instructions](docs/instructions/AGENT.md) | How AI agents must operate in this repository |
| **AI workflow** | [Workflow and evidence rules](docs/instructions/AI-WORKFLOW.md) | Skills, tools, memory, task and work-record lifecycle |
| **Skills** | [Repository skills](.agents/skills/README.md) · [Skill registry](docs/skills/registry.md) | Reusable task procedures available to compatible agent clients |
| **Tools** | [Tool inventory](docs/tools/inventory.md) | Tool capabilities, discovery and availability recording |
| **Knowledge** | [Knowledge base](docs/knowledge/README.md) | Validated concepts, glossary, baselines and references |
| **Memory** | [Current project state](docs/memory/current-state.md) | Compact context for resuming work |
| **History** | [Work ledger](docs/history/README.md) | Decisions, milestones and auditable AI-assisted work |
| **Engineering** | [Engineering practices](docs/PRACTICES.md) | Correctness, testing, benchmarking, safety and Git rules |

## Current engineering focus

Two target systems drive the next CPU/GPU work:

- **Fedora:** Intel i5-13600K, RTX 5060 Ti 16GB, 32GB RAM.
- **Dell Precision T5500:** Intel Xeon X5675, 2× V100 16GB, 96GB RAM reported; actual hardware and power/cooling configuration must be verified.

The planned work establishes safe CPU ISA dispatch, Q4 quantization, a separate Volta path, shared host-resident lookup tables, GPU-local expert residency, measured CPU/GPU cooperation, and first-run autotuning. These remain planned until their [phase task acceptance criteria](docs/TASKS.md) pass.

## Project layout

- `01-qwen3-inference/` — Linux x86-64 inference engine and PTX GPU backend.
- `02-baremetal-os/` — separate bare-metal operating-system project; not required for ordinary Linux inference.
- `03-minigpt-train/` — Mini-GPT trainer.
- `04-ring1-kernel-surgeon/` — hypervisor/kernel research project.
- `05-ebpf-jev/` — eBPF LSM project.
- `docs/` — user documentation, tasks, research, planning, instructions, memory, knowledge, skills/tools integration and history.
- `.agents/skills/` — repository-managed reusable Agent Skills.

## Contribution and verification

Read [engineering practices](docs/PRACTICES.md), [agent instructions](docs/instructions/AGENT.md) and the applicable [task checklist](docs/TASKS.md) before making changes. Keep claims tied to evidence, preserve regression tests, and never commit model weights, generated binaries or credentials.

**License:** [MIT](LICENSE)
