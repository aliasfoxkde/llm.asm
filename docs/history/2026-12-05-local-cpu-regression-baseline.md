# Local CPU regression baseline — 2026-12-05

**Host:** execution container reports AMD Ryzen 7 5700U with Radeon Graphics, x86_64, 16 visible CPUs. This is neither the Fedora i5-13600K target nor the T5500 X5675 target.

## Validation run

The CPU-only Make targets passed: `test-math`, `test-cpu-features`, `test-cpu-gate`, `test-cpu-topology`, `test-inkling-moe-dispatch`, `test-iq4-nl-dispatch`, `test-iq4-nl-runtime`, `test-safe-math`, `test-safe-q8`, and `test-safe-dispatch`. The run covers dispatch/gating, arithmetic references, no-AVX audits and safe CPU operator tests. The complete console output is retained in [the run log](evidence/2026-12-05-local-cpu-regression-baseline.txt).

No model inference or performance timing was run: this environment does not expose `nvidia-smi`, has no Qwen3 benchmark model staged, and is not either target system. The project benchmark protocol excludes this host as a replacement for target measurements.

## Target benchmark evidence and blockers

- Existing Fedora and T5500 Qwen3 paired CPU measurements are recorded in [P1.14](2026-12-04-p1-14-qwen3-cpu-benchmark.md) and [P1.5e2](2026-12-04-p1-5e2-t5500-baseline.md).
- Existing pinned upstream Inkling CPU baseline on the T5500 is recorded in [P0.11a](2026-12-04-p0-11-inkling-reference-baseline.md). This is not `llm.asm` Inkling inference.
- A fresh read-only T5500 SSH preflight still returned `No route to host`; the T5500 target cannot be refreshed from this host.
- RTX/V100 runtime tests remain behind the existing occupancy and physical-safety gates. The current environment lacks NVIDIA inventory tooling, so no fresh GPU state was inferred and no GPU workload was started.

There is still no `llm.asm` end-to-end Inkling generation or performance benchmark. Preserve that as an explicit delivery gap.
