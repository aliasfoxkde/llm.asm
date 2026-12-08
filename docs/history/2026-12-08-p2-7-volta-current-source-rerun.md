# P2.7 current-source V100 smoke rerun

**Date:** 2026-12-08 UTC. **Host:** T5500 `192.168.0.203`. **Result:** pass; one bounded single-CTA PTX smoke, no throughput claim.

The checked-in C Driver API harness and `shared/volta_smoke.ptx` were copied to a temporary directory on T5500, compiled there with GCC 13.3 and CUDA 12.9 headers and the installed CUDA Driver API, then run while holding `/home/mkinney/LLM/.gpu.lock` and exposing only GPU1 by UUID.

The process selected visible device 0, which resolved to Tesla V100-SXM2 at PCI `0000:04:00.0`, CC7.0. The `add_seven_u32` kernel returned all 16 expected values. The harness SHA-256 is `c72e2612ad4fcc10816922fd656bf0407a17d9beb17a11fade5c8a9aa3b5f3cd`; PTX SHA-256 is `5f46795d6001f35d1d2d842a3ea308b4b49a49e56267bfa546ea73b67a96161e`.

GPU0 remained at 14,855 MiB / 0%. Before execution GPU1 was 0 MiB / 0%, 25.92 W and 42°C; three seconds after cleanup it was 0 MiB / 0%, 27.83 W and 43°C. Both reported configured limits were 150 W. The lock was available after the run. No sustained load was applied.

Raw output, telemetry and lock check: [run record](evidence/2026-12-08-p2-7-volta-current-source/run.txt). The compiled harness is retained as [smoke binary](evidence/2026-12-08-p2-7-volta-current-source/smoke). This only reconfirms bounded CC7 PTX execution; it does not validate production model routing, throughput, Qwen4/Inkling, or close the physical integration gate P0.7.
