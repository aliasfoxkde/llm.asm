# P2.13j — Bounded Volta KV8/KV16 comparison

**Measured:** 2026-12-09 06:24–06:34 UTC on T5500 (`192.168.0.203`), using branch source at `ac3804c` plus the P2.13j Make targets. A fixed 22-token Qwen3-0.6B Q8_0 prompt ran at context 256 with eight greedy output tokens. Physical GPU1 was exposed by UUID under the shared GPU lock.

## Results

The matched matrix interleaved three FP32 controls, three KV8 runs and three KV16 runs. All outputs produced the same eight greedy token IDs. Matched FP32 medians were 557.25 prompt / 484.50 decode tok/s. KV8 measured 549.49 / 476.81 tok/s (98.85% / 98.32% of FP32); KV16 measured 555.23 / 483.18 tok/s (99.88% / 99.64%). Neither variant improved latency in this short workload.

Across 151,936 compared logits, KV8 had cosine 0.9987366, max absolute drift 1.70848, RMSE 0.40319 and KL 0.0025108. KV16 had cosine 0.999999945, max absolute drift 0.009601, RMSE 0.001981 and KL `4.7722e-8`. Repeated logits were bitwise stable within each tested variant. The preliminary six variant requests and the matched six variant requests all generated the same greedy tokens.

GPU1 telemetry sampled every 100 ms reached 1,099 MiB, 72% utilization, 133.67 W and 46°C against the unchanged 150 W configured limit. GPU1 returned to 0 MiB / 0%; the shared lock was free. GPU0 remained at its recorded 14,889 MiB allocation and was not exposed to the test.

## Scope and decision

The Makefile now builds separate Volta KV8/KV16 host variants behind the existing CC7 route and no-AVX audit. Keep them experimental. This fixed prompt does not validate long-context behavior, memory savings, model-level quality or production KV policy; KV8's logit drift is material even though greedy tokens matched. No full-model support boundary changes. P2.13 remains partial.

## Evidence

- [Raw artifacts, source patch, binaries, logits, logs and telemetry](evidence/2026-12-09-p2-13j-volta-kv-variants/)
- [Evidence verifier](../../scripts/test_p2_13j_volta_kv_evidence.py)
- Validation target: `make test-p2-13j-volta-kv-evidence`
