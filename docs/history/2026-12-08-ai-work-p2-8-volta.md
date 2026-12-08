# AI-assisted work record — P2.8 Volta operator checks

- **Date/time:** 2026-12-08 UTC; final validation at 07:54 UTC.
- **Task IDs:** P2.8, documentation refresh.
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Start commit:** `1a52191`.
- **End commit:** `f770f4f` (Volta Q8 and ternary operators).
- **Agent/runtime:** Codex API; exact model build unavailable.
- **Skills:** `task-execution`, `hardware-inventory`, `benchmarking`, `docs-maintenance`; local project copies under `.agents/skills/`. Exact skill revisions unavailable. Instructions were previously read in this thread.
- **Tools:** shell via `exec_command`; `make`, Python 3, `py_compile`, SSH/SCP to numeric IP `192.168.0.203`, CUDA Driver API through test scripts, `nvidia-smi`, `git`, and patch editing.
- **Scope:** extract existing Q8 and ternary decode/prefill kernels into standalone CC7.0 PTX modules, verify operator parity on physical T5500 GPU1, and refresh phase evidence. No production kernel was rewritten.
- **Files/artifacts:** [operator report](2026-12-08-p2-8-volta-matvec.md), [raw results and hashes](evidence/2026-12-08-p2-8-volta-matvec/validation.txt), `scripts/extract_volta_kernel_ptx.py`, `scripts/test_extract_volta_kernel_ptx.py`, and three operator harnesses referenced in the report.
- **Tests:** `make test-volta-ptx-extraction` passed (5 tests); `python3 -m py_compile` passed for all five Volta Python scripts; `make docs-check` passed (6 checker tests); all three Make targets passed on T5500 GPU1 under the shared GPU lock.
- **Measurements:** correctness only. Q8_0 × FP32 `matvec_q8`: 37 rows, K=2048, max abs error 1.1097636e-6 and max rel error 7.6224842e-7. Ternary `matvec_t2q`: 37 rows, K=2048, five tail rows, max abs error 0.00012207031. Ternary `matmul_t2q`: 3 tokens × 37 rows at K=2048, max abs error 0.00012207031. No latency/throughput measurement. GPU1 returned to 0 MiB / 0% under the configured 150 W setting; GPU0 was not selected.
- **Decisions:** retain the production CC8.0 capability guard and mark P2.8 in progress; isolated operator JIT/parity is not a host-routing or model-support claim.
- **Evidence class:** source-verified, test-verified, runtime-observed. No performance benchmark.
- **Limitations/blockers:** production host still resolves the sm_80 function set and has no CC7 backend table; no full Qwen3 model run or Qwen4/Inkling project runtime. RTX work remains gated as documented. CPU pilot P0.19b.2 remained active on CPUs 0–5 and was not overlapped by remote CPU benchmarks.
- **Next task:** P2.8 architecture-selected host module/function table with explicit unsupported-operation handling and deterministic dispatch tests.
