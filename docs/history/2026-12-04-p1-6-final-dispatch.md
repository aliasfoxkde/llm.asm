# P1.6 — ISA dispatch regression coverage complete

- **Date:** 2026-12-04
- **Task ID:** P1.6
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Source commit:** `3b8ca52ba92fdcce609276d661a3aca0cae9fd11`
- **End commit:** `f2200e103b931e1ea5f8774154ec739210192cdc` (evidence and task-status commit)
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, and `docs-maintenance` repository skills applied.
- **Tools:** SSH, NASM, Make, Python gate/topology scripts, CPU affinity, T5500 safe/optimized binaries.
- **Acceptance evidence:** nine mocked CPUID/XCR0 decoder cases; nine mocked startup-policy cases; unsupported diagnostic and status-2 contract; supported `--cpu-info`/`--help` routes; live P/E-core selection on the Fedora i5; SAFE_CPU X5675-class and AVX2-class mocks; complete no-VEX/AVX SAFE_CPU audit; actual T5500 SAFE_CPU selection and inference; actual T5500 optimized binary rejection before model load.
- **Validation:** `make test-cpu-gate test-cpu-features test-cpu-topology` passed on source commit `3b8ca52` on Fedora. P/E CPUs 0 and 12 both selected `AVX2_Q8`. On T5500, optimized `--cpu-info` returned unsupported; the inference route exited 2 with the expected message. SAFE_CPU selected `SCALAR_Q8_SAFE` on the X5675 and completed P1.5e2.
- **Evidence:** [prior decoder/topology results](evidence/2026-12-04-p1-6-cpu-dispatch-tests.txt), [SAFE_CPU mock gate](evidence/2026-12-04-p1-5e1-safe-dispatch.txt), [live T5500 rejection](evidence/2026-12-04-p1-6-t5500-optimized-dispatch.txt), [P1.5e2 actual safe execution](2026-12-04-p1-5e2-t5500-baseline.md).
- **Documentation commit:** `f2200e103b931e1ea5f8774154ec739210192cdc`.
- **Limitations:** No inference attempt was made with the optimized binary on X5675; it was verified to reject before load. No V100 or RTX kernel was run.
