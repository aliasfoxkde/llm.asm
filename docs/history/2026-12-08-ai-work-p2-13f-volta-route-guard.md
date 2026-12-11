# AI work record — P2.13f Volta route guard

- **Date:** 2026-12-08.
- **Task:** P2.13f, close the dual-device ambiguity in the experimental T5500 Volta route.
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Start commit:** `ce6798b`; changes were validated from a dirty working tree.
- **Skills used:** `hardware-inventory`, `benchmarking`, `task-execution`, `docs-maintenance`; instructions were read from `.agents/skills/`.
- **Tools:** `rg`, `sed`, `git`, NASM, Make, Python PTX tests, `ssh`/`scp` to numeric IP `192.168.0.203`, T5500 `ld`, `ldd`, `flock`, `nvidia-smi`, and SHA-256.
- **Decision:** Make-level UUID filtering was insufficient as a safety boundary because a manual launch could expose both V100s and select visible ordinal 0. Add a GPU_VOLTA-only visible-device-count check before ordinal selection and context/module initialization; keep the generic sm_80 route unchanged.
- **Evidence:** A production `gpu_init` harness observed two visible devices and exited through the new error before context creation. A separate UUID-filtered Q8 operator test selected GPU1 by its PCI bus and matched an independent F64 oracle. GPU0 allocation was unchanged; GPU1 returned to idle.
- **Limitations:** T5500's tested Qwen3 `.asmbin` fixture was not present in the searched model paths, so this change did not produce an end-to-end model result or throughput baseline. Qwen4/Inkling remains outside the runtime. Local final link requires `libcuda.so.1`, absent on the WSL build host; fresh objects linked successfully on T5500.
- **Record:** [P2.13f audit](2026-12-08-p2-13f-volta-route-guard.md); [raw manifest and output](evidence/2026-12-08-p2-13f-volta-route-guard/manifest.json).
