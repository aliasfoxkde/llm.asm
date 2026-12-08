# P0.19b.2 CPU pilot — 2048-token run checkpoint

**Started:** 2026-12-08 03:03 UTC on T5500 `192.168.0.203`. The fresh run is in `/tmp/p0-19b-cpu-run-20261208-2048`; no score is available until all three 100-item arms and paired analysis finish.

## Run pins and process state

- Runner: PID 381486, `/tmp/run_mmlu_pro_cpu_pilot_resume_2048.py`; SHA-256 `99a58bfde171773ec67ad9c631c8ec30a483bc3def9aaab87edfe70c92fdd9e7`, matching the local committed source.
- Settings: six CPU threads, CPUs 0–5, GPU layers 0, CUDA hidden, context 4096, batch/ubatch 512/128, one sequence, F16 KV, deterministic sampling, 2048 completion-token cap.
- Dataset SHA-256 `e4e09750e7ab2c69054d6684de163c8fe9f136922e2eafc34bc941f3410ff75f`, server SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`, and all four model/adapter/n-gram file hashes matched the protocol manifest. The runner wrote its manifest at 03:08 UTC and started the first arm, Qwen4 IQ3_XXS + Pi-Agent v2. The pinned model loaded successfully, and the excluded warm-up returned `2` in 31.439 s (35 prompt tokens at 2.353 tok/s; 33 generated tokens at 1.932 tok/s).
- At 03:32 UTC the first adapter arm had five scored items: four valid/correct and one valid/incorrect. It reached eight records at 03:38 UTC and nine at 03:59 UTC; the latest, ID 1657, was valid/correct. These are interim counts only, not a score; no arm or paired analysis has finished.
- During scored generation the server process (PID 382665) used about 589% CPU (5.89 logical CPUs, or 98.2% of the six-CPU allocation); at 03:59 UTC observed core temperatures were 70–74 °C against an 80 °C high threshold. GPU0 remained 0%/14,855 MiB, held by existing user server PID 1164; GPU1 remained 0%/0 MiB. This is a CPU-only upstream reference run, not `llm.asm` model support or a GPU benchmark.
- **Contention incident:** at 03:27:49 UTC, a P1.439 `make test-inkling-layer4-moe-ffn-project` validation target unexpectedly launched its P1.433 reference capture on CPU0 while the pilot occupied CPUs0–5. The remote capture ended around 03:27:50; no GPU work ran. Its brief overlap can perturb the pilot's CPU latency data; preserve this fact in final analysis and do not represent the benchmark sample around that interval as uncontended. No further T5500 CPU command will run until the pilot finishes.
- Periodic telemetry monitor: PID 381658; output `telemetry-periodic.txt` in the run directory.
- Existing user server PID 1164 is unchanged. GPU0 showed 0% and 14,855 MiB allocated by that service; GPU1 showed 0% and 0 MiB. Initial observed temperatures were 51°C/41°C for GPUs 0/1 and 43°C for the hottest visible CPU core. These are observations, not a full power-safety finding.

## Validation and tooling scope

Before launch, Ruff format/check, Python compilation, all 12 CPU-pilot unit tests, `make docs-check` (including six documentation-checker tests), rejection of the old 512-token manifest for resume, and `git diff --check` passed. The Python script only orchestrates the pinned upstream llama.cpp HTTP reference, validates artifacts and records measurements; it is not an `llm.asm` inference kernel. Production kernel work remains native C/NASM.

The 128- and 512-token partial runs remain diagnostic-only and are excluded. Do not report quality or throughput results until all three arms pass the protocol and the raw records and summary are validated.
