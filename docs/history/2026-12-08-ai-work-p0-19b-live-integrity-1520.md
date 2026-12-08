# AI work record — P0.19b integrity refresh, 15:20 UTC

- **Task:** Revalidate all observed pilot rows and preserve live CPU/resource measurements.
- **Skills:** `benchmarking`, `hardware-inventory`, `docs-maintenance`.
- **Tools:** SSH to `192.168.0.203`, pinned auditor, `ps`, `taskset`, `sensors`, `nvidia-smi`, Git and docs checks.
- **Result:** Qwen4 base and adapter each 100/100, Inkling 48/100; all 248 observed rows passed integrity. No scores computed.
- **Measurement:** One engineering request (ID 11357) took 99.074 s; prefill 127 tokens at 1.294 tok/s, decode two tokens at 1.088 tok/s; valid but incorrect.
- **Resources:** Server remained on CPUs 0–5 and CPU-only; sampled temperatures 68–77°C against an 80°C high threshold. GPU0 untouched; GPU1 idle.
- **Evidence:** [report](2026-12-08-p0-19b-live-integrity-1520.md), [audit](evidence/2026-12-08-p0-19b-live-audit-152025Z.json), [request](evidence/2026-12-08-p0-19b-inkling-item-11357-summary.json), [resources](evidence/2026-12-08-p0-19b-live-resources-152025Z.txt).
