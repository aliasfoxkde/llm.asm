# P0.19b.2 CPU pilot — 2048-token run checkpoint

**Started:** 2026-12-08 03:03 UTC on T5500 `192.168.0.203`. The fresh run is in `/tmp/p0-19b-cpu-run-20261208-2048`; no score is available until all three 100-item arms and paired analysis finish.

## Run pins and process state

- Runner: PID 381486, `/tmp/run_mmlu_pro_cpu_pilot_resume_2048.py`; SHA-256 `99a58bfde171773ec67ad9c631c8ec30a483bc3def9aaab87edfe70c92fdd9e7`, matching the local committed source.
- Settings: six CPU threads, CPUs 0–5, GPU layers 0, CUDA hidden, context 4096, batch/ubatch 512/128, one sequence, F16 KV, deterministic sampling, 2048 completion-token cap.
- Dataset, server, and model/adapter files are pinned in protocol v3 and re-hashed by the runner before inference. The first large model artifact matched its expected hash at 03:04 UTC; remaining checks were still running at the last observation. No model server, warm-up or scored response had started at that point.
- Periodic telemetry monitor: PID 381658; output `telemetry-periodic.txt` in the run directory.
- Existing user server PID 1164 is unchanged. GPU0 showed 0% and 14,855 MiB allocated by that service; GPU1 showed 0% and 0 MiB. Initial observed temperatures were 51°C/41°C for GPUs 0/1 and 43°C for the hottest visible CPU core. These are observations, not a full power-safety finding.

## Validation and tooling scope

Before launch, Ruff format/check, Python compilation, all 12 CPU-pilot unit tests, `make docs-check` (including six documentation-checker tests), rejection of the old 512-token manifest for resume, and `git diff --check` passed. The Python script only orchestrates the pinned upstream llama.cpp HTTP reference, validates artifacts and records measurements; it is not an `llm.asm` inference kernel. Production kernel work remains native C/NASM.

The 128- and 512-token partial runs remain diagnostic-only and are excluded. Do not report quality or throughput results until all three arms pass the protocol and the raw records and summary are validated.
