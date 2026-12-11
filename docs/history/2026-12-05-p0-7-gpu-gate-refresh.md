# P0.7a — T5500 GPU occupancy and safety gate refresh

A read-only SSH inventory at 2026-12-05T22:56:35Z found one existing `llama-server` process using 2,492 MiB on GPU0 and 308 MiB on GPU1. Both devices reported 0% utilization, but GPU1 was not allocation-free. The server process was not touched. This differs from the user's stated intent to reserve GP1 for testing, so no test was launched.

Both devices enumerate as V100-SXM2-16GB, CC 7.0, under driver 580.196.07. GPU1 reported 49 C, 46.88 W draw and a 150 W limit. PSU DMI access was denied; the carrier and cabling were not identified. The software power limit does not establish board/carrier safety. The physical P0.7 gate remains blocked, as does Volta execution because the current PTX path requires CC 8.0+.

Evidence: [sanitized passive capture](evidence/2026-12-05-t5500-gpu1-passive-gate.txt) and [machine-readable manifest](evidence/2026-12-05-t5500-gpu1-passive-gate.json). No GPU lock, load, benchmark, module launch, stress test, power/clock change or reset was performed.
