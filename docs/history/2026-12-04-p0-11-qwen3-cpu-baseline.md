# P0.11 Qwen3 CPU baseline follow-up

- **Date/time:** 2026-12-04, America/Chicago
- **Task IDs:** P0.11; DOC.6–DOC.9 cross-checked
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `97b2e542a6f38766bd078931f07d356d9c11e45f`
- **End commit:** recorded in the repository commit containing this follow-up
- **Agent/runtime:** Codex CLI 0.149.0; model identifier unavailable
- **Skills:** `iterative-system-enhancement` (`/home/mkinney/.codex/skills/iterative-system-enhancement/SKILL.md`), repository `task-execution`, `hardware-inventory`, `benchmarking`, and `docs-maintenance` skills (`.agents/skills/*/SKILL.md`); procedures followed for scoped task execution, host resource checks, benchmark caveats, evidence and status records
- **Tools:** shell/`exec_command`, SSH alias `fedora`, `git`, `rg`, Python 3, GCC, NASM, linker, `sha256sum`, `nvidia-smi`, `uptime`, `free`, `taskset`, `nice`; no MCP route, subagents, or GPU execution
- **Scope:** resolve the Fedora CPU fixture gap for the current Qwen3-supported path, fix silent zero-check snapshot regression behavior, and record bounded quality/performance smoke evidence
- **Files/artifacts:** `scripts/regress.py`, `scripts/test_snapshot.py`, Phase 0 checklist, task index, current-state memory, baseline knowledge, this record, and linked raw evidence under `docs/history/evidence/`

## Results

The Qwen3-0.6B Q8_0 fixture was fetched at immutable revision `c1899de289a04d12100db370d81485cdf75e47ca`; its converted `.asmbin` SHA-256 is `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`. The pinned tokenizer and reconstructed WikiText test split hashes are in the [machine-readable manifest](evidence/2026-12-04-fedora-qwen3-06b-baseline-manifest.json). Model weights stayed in host scratch and were not added to Git.

The CPU build and pure-assembly math/SIMD suite passed. All 16 server-response tests passed. The corrected combined regression passed 5/5 checks: four exact token goldens and 27 KV snapshot checks. The optional loader robustness run passed 470 corrupt-file cases (58 accepted as still valid inputs, 412 rejected, with no crash or hang). A negative snapshot test now fails clearly on a missing required model.

The one-chunk WikiText check returned PPL `12.2721 ± 2.6910`, scoring 255 tokens at context 512 in 38 seconds. This is preliminary and has high sampling uncertainty. A three-run 32-token decode smoke at two threads, CPUs 0–3 and `nice -n 19` yielded `25.90`, `38.60`, and `36.85 tok/s` (median `36.85`); host load averaged roughly 8–10 on 20 logical CPUs. Treat this as a noisy reference only. The [CPU baseline manifest](evidence/2026-12-04-fedora-qwen3-06b-baseline-manifest.json) includes inputs, hashes, setup, results and limitations.

## Harness correction

Before the fix, `test_snapshot.py` silently skipped a missing model and exited successfully with no checks; `regress.py` passed only `--gpu-model`, so a CPU snapshot run could become a false 0/0 pass. The snapshot script now preflights each selected binary’s corresponding model and exits nonzero if it is absent. The regression wrapper passes the model to both CPU and GPU slots, parses the snapshot summary and rejects zero checks or any failed check. The negative-model run and combined 5/5 run are recorded above.

## Blockers and next task

P0.11 remains **blocked for complete target coverage**. The Fedora result validates only the existing Qwen3 CPU route, not Inkling. The X5675 has SSE4.2 and no AVX, while this binary contains AVX2/FMA/F16C requirements. No runnable Inkling artifact is staged. RTX runtime tests remain blocked by occupancy and lack of the shared GPU lock. T5500 V100 execution remains behind the unresolved physical power/cooling/carrier gate. No speculative kernel rewrite, Volta stress test or hybrid scheduler was started.

Next atomic task: reconcile remaining P0 statuses and proceed to P1.1, a source/object-level safe ISA audit, before CPU dispatch or fallback changes.

## Evidence

- **Tests:** CPU build and math passed; 16/16 server tests; combined regression 5/5; loader robustness 470/470; missing-model negative test behaved as expected; `python3 -m py_compile scripts/regress.py scripts/test_snapshot.py` passed.
- **Measurements:** one-chunk Qwen3 WikiText PPL and three short decode runs; no GPU or Inkling measurement.
- **Raw artifacts:** [build/math](evidence/2026-12-04-fedora-qwen3-06b-cpu-build-math-retry.txt), [server tests](evidence/2026-12-04-fedora-qwen3-06b-server-tests.txt), [combined regression](evidence/2026-12-04-fedora-qwen3-06b-combined-regress.txt), [loader fuzz](evidence/2026-12-04-fedora-qwen3-06b-loader-fuzz.txt), [negative fixture check](evidence/2026-12-04-fedora-snapshot-missing-model-negative.txt), [WikiText PPL](evidence/2026-12-04-fedora-qwen3-06b-wikitext-ppl.txt), [decode smoke](evidence/2026-12-04-fedora-qwen3-06b-decode-smoke.txt), [dataset acquisition](evidence/2026-12-04-fedora-wikitext-parquet-fetch.txt).
