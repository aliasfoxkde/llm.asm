# P2.13k — Context-1024 natural-text CPU/Volta parity

**Measured:** 2026-12-09 06:49 UTC on T5500 (`192.168.0.203`) using Qwen3-0.6B Q8_0 and the P2.13i CPU/Volta binaries. Branch HEAD was `4ef3107`; the binaries were built from source commit `2c770ee` and their SHA-256 values match the preserved P2.13i artifacts. The 567-token natural-text retrieval prompt was evaluated at context 1024 with greedy generation, temperature 0, seed 42, and up to 16 tokens.

## Results

One SAFE_CPU run used six threads pinned to CPUs 0–5: 4.67 prompt / 3.42 decode tok/s, 520% process CPU, 123.28 seconds wall time, 758,144 KiB peak RSS. One Volta run exposed only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` under the exclusive host lock and used one host thread: 524.83 prompt / 371.44 decode tok/s, 95% process CPU, 1.51 seconds wall time, 734,064 KiB peak RSS.

Both returned `RIVER-4821` and generated token IDs `49,18793,12,19,23,17,16`. The 151,936 final prefill logits were finite and matched with cosine `0.999999999997351`, maximum absolute difference `4.673004e-5`, and RMSE `1.061430e-5`. This is one matched workload pair, not a statistical performance comparison or broad quality result.

## Power and cleanup

At 100 ms telemetry sampling, GPU1 reached 1,151 MiB, 99% utilization, 50°C and **156.20 W**, while `nvidia-smi` continued to report the configured limit as 150 W. No power limit or clock setting was changed. A later passive sample showed GPU1 back at 0 MiB / 0% / 25.46 W / 41°C with the shared lock available. GPU0's hosted `llama-server` remained at 14,889 MiB and 0%; it was never exposed to the test or changed.

This new sampled exceedance reinforces the unresolved P0.7 physical/power blocker. No further GPU workload was started. Do not infer that the configured value is a hard electrical ceiling or that this result clears sustained/dual-GPU work.

## Evidence

- [Raw logs, model/prompt identity, logits, telemetry and cleanup snapshot](evidence/2026-12-09-p2-13k-long-context/)
- [Deterministic evidence verifier](../../scripts/test_p2_13k_long_context.py)
- Validation target: `make test-p2-13k-long-context`
