# P0.19b.2 CPU pilot checkpoint

**Recorded:** 2026-12-08 02:17 UTC. The 512-token run was active at this checkpoint; a later cap diagnostic and stop are recorded below. No arm or comparison was completed.

## Run identity and controls

- T5500: `192.168.0.203`, Intel Xeon X5675, six physical cores; test server affinity CPUs 0–5, six inference and batch threads, one HTTP thread, one sequence, context 4096, F16 KV, batch/ubatch 512/128.
- Upstream llama.cpp server commit `72a780e`, binary SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`; CUDA hidden and GPU layers 0.
- Dataset is the pinned 100-item file, SHA-256 `e4e09750e7ab2c69054d6684de163c8fe9f136922e2eafc34bc941f3410ff75f`.
- Completion cap 512; arm order is Pi-Agent v2, Qwen4 base, then Inkling base.
- Runner PID 366139, current server PID 367343; output directory `/tmp/p0-19b-cpu-run-20261208-512`. The runner is detached with line-buffered JSONL records and can be resumed after validating saved records and pins.

## Checkpoint evidence

The first arm has 2/100 responses. Both finished with `stop`, had visible final answers, and passed the strict parser; both happened to match the gold answer. These two items are only a run-health check, not a quality estimate. At the latest sample the server used 591% CPU, 22,802,824 KiB RSS, 12 OS threads with affinity 0–5. Sampled CPU cores were 60–68 C. GPU1 was 0%/0 MiB; GPU0 remained the user's server at 14,855 MiB.

- [Initial run manifest](evidence/2026-12-08-p0-19b-512-token-run/initial_run_manifest.json)
- [Initial model props, warm-up and first two response rows](evidence/2026-12-08-p0-19b-512-token-run/adapter-arm-initial/)
- Corrected runner SHA-256: `19b0d515b46caed59c8434bde0c7f38742504de54fd8eb177bb228c9f11e4d47` (local and remote copies match).
- The launcher output file was transient and is not present in the retained evidence tree.

The completed baseline still requires 100/100 responses for all three arms, raw-output and manifest preservation, scoring/paired analysis, and quality review. This run is an upstream llama.cpp reference; it is not `llm.asm` model support.

## Recovery validation update (2026-12-08 02:37 UTC)

The live adapter arm has advanced to 7/100; all seven responses stopped normally and passed strict answer parsing (six correct). These are still a nonrepresentative small sample. The full current manifest passed the stricter resume validator. Resume now requires the original running manifest and exact hashes/settings/affinity/device pins. A current recovery copy is deployed at `/tmp/run_mmlu_pro_cpu_pilot_resume_512.py`, SHA-256 `3df0a87f7290a1925882670834b8c7925c4b1d3671571beff7985e03ddf47c9c`. The active PIDs and output directory are unchanged.


## Subsequent cap outcome (2026-12-08 02:50 UTC)

The 512-token run was stopped after 9/100 adapter-arm requests when one response reached `finish_reason=length` at 512 tokens without a final answer. The preserved partial output is diagnostic only. Protocol v3 raises the cap to 2048; the next scored run requires a fresh output directory. See [the 512-token diagnostic](2026-12-08-p0-19b-512-token-diagnostic.md).
