# ARM64 and Android mobile scope planning

**Date:** 2026-12-04  
**Branch:** planning/inkling-cpu-quant-hybrid-autotune  
**Type:** research and documentation update

## Objective

Capture ARM64 portability, Android deployment and phone-as-local-server as future scope without disrupting the current x86/NVIDIA implementation sequence.

## Changes

- Added source-backed feasibility research for Linux AArch64, NEON, runtime HWCAP dispatch, Android NDK, Adreno Vulkan, Qualcomm QNN/Hexagon and Android lifecycle constraints.
- Added P6 with 14 atomic tasks, entry conditions, sequencing, acceptance gates, security requirements and a separate phone-server go/no-go.
- Updated task navigation, roadmap, feature matrix, decision log, knowledge references, current-state memory and research/history indexes.
- Added D-010 to keep ARM/mobile as a portable downstream backend workstream.
- Classified phone serving, Vulkan and QNN/Hexagon as stretch/exploratory; no support claims were promoted.

## Research conclusions

- Qualcomm's Snapdragon 6 Gen 3 page lists 64-bit Kryo CPU, Adreno GPU, Hexagon, HVX/scalar acceleration, OpenCL 2.0 and Vulkan 1.1. This does not establish exact handset CPU extensions, accelerator delegation or sustained performance.
- ExecuTorch documents Android arm64-v8a deployment and CPU, Vulkan and Qualcomm backend families. Its Qualcomm backend requires target SoC support by the selected chipset enumeration; higher-tier examples do not prove SM6475 support.
- Android background execution, Doze, App Standby and OEM restrictions make always-on phone serving a lifecycle/security task, not simply a Linux daemon compiled for ARM.
- Physical RAM, not virtual RAM/swap, is the model-residency budget.
- Initial workload fit is small quantized models and specialist tasks; phone serving is optional and must pass thermal, energy, network and security gates.

## Work performed

- Read repository branch state and existing task, roadmap, feature, memory, decision, reference and research indexes before editing.
- Reviewed Qualcomm, ExecuTorch and Android primary documentation.
- No local checkout, coding agent, repository skill or local host tool was invoked.
- No source code was changed; no build, test, device inspection, benchmark, Android installation or ARM runtime validation was performed.

## Validation status

- Documentation files committed together in one branch commit.
- New/updated internal links were cross-checked against the repository tree and files created in this update.
- Automated Markdown link validation and local rendering remain for DOC.10.
- All P6 tasks remain todo. This record documents planned scope, not implementation completion.
