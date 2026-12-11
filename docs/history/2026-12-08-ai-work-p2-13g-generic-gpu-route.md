# AI work record — P2.13g generic GPU route guard

- **Date:** 2026-12-08 UTC.
- **Task:** P2.13g; audit and close the production multi-GPU ordinal-selection gap.
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Starting commit:** `f085967`.
- **Agent/client:** Codex API session; exact model version unavailable.
- **Skills read and used:** repository `hardware-inventory`, `task-execution`, `benchmarking`, and `docs-maintenance` in `.agents/skills/`.
- **Tools/commands:** local `git`, `rg`, `sed`, `make`, NASM, Python, `git diff --check`, `make docs-check`; SSH/SCP to T5500 numeric IP `192.168.0.203`; remote `ld`, `flock`, CUDA Driver API Q8 PTX harness, and `nvidia-smi` telemetry. No GPU0 work was initiated.
- **Finding:** the count guard was conditional on `GPU_VOLTA`. Although the ordinary sm_80 path rejected the observed V100 by CC before context creation, it selected ordinal 0 first. Made the guard universal in `shared/gpu.asm` and documented the UUID/one-visible-device requirement.
- **Files changed:** `shared/gpu.asm`; GPU guide, P2 task/index, feature matrix, validated capability knowledge, current memory, history report/index, and this record; raw evidence is under `docs/history/evidence/2026-12-08-p2-13g-generic-gpu-route/`.
- **Validation:** normal GPU and Volta host objects assembled. `make -B gpu-volta` passed 5 PTX extraction tests and 3 module-builder tests; the worker could not link the full target because `libcuda.so.1` is absent locally. Current Volta and ordinary sm_80 production guard fixtures were each linked against their respective `gpu.o` and rejected two visible devices on T5500 before context creation. The UUID-pinned GPU1 Q8 matvec passed 37 rows against the independent F64 oracle (maximum absolute error `1.1097636e-06`). GPU0 remained at 14,855 MiB/0%; GPU1 returned to 0 MiB with the configured 150 W cap; shared lock was free. `make docs-check` and `git diff --check` passed.
- **Evidence class:** source-verified, test-verified, and runtime-observed. Raw output and telemetry are linked above.
- **Limitations:** no normal sm_80 final link or runtime was available on the worker; the worker has no `libcuda.so.1`. This change does not establish GPU throughput, Qwen4/Inkling support, RTX runtime support, or sustained/dual-GPU safety.
- **Implementation commit:** `afd98ee` (`fix(gpu): fail closed on ambiguous device routes`), pushed to the working branch. This record is committed in the following history-only commit.
