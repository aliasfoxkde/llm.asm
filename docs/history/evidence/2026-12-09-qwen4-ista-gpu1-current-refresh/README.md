# P0.19f.8 T5500 Qwen4 GPU1 refresh evidence

This directory contains the manifest and raw observations for the 2026-12-09 05:32 UTC, one-request ISTA Qwen4 GPU1 smoke. It is a reference-runtime result, not an `llm.asm` feature claim.

- `manifest.json`: model/runtime identity, request result and peak telemetry summary.
- `remote-run.txt`: command output, before/after device state, response and sampled telemetry.
- `raw/remote-artifacts.txt`: server log, HTTP response, health result, process snapshot and raw `nvidia-smi dmon` samples.
- `wrapper-failure-dmon.txt`: read-only samples from the first shell-wrapper attempt; that attempt did not launch inference.
- `post-cleanup-check.txt`: later process, GPU and shared-lock check; GPU0's pre-existing server is expected to remain present.

Artifact hashes were not recomputed during this short refresh; see the linked P0.19f.7 evidence for the pinned hashes. The first wrapper's orphaned monitor was stopped after its path and PID were verified; the corrected run confirmed lock release and GPU1 memory cleanup.
