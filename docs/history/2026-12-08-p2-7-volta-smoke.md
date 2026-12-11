# P2.7 bounded Volta PTX smoke

**Date:** 2026-12-08 UTC.  
**Disposition:** passed on physical T5500 GPU1; no sustained load or model inference.

Added an isolated test-only Driver API host harness and PTX module (`.version 6.0`, `.target sm_70`). The kernel processes one 16-element `uint32` vector in one 32-thread CTA, adds seven to each value, and writes the result to device memory. The host verifies selected-device CC and PCI bus ID, loads the test module, launches once, synchronizes, copies results back, and checks all 16 values.

On T5500, `CUDA_VISIBLE_DEVICES=1` selected physical GPU1 at PCI `0000:04:00.0`, CC7.0. The kernel JIT-loaded and all output values matched. GCC used `-std=c11 -O2 -Wall -Wextra -Werror` and linked the installed CUDA Driver API. The configured power limit remained 150 W. A post-run sample showed GPU1 at 0 MiB/0%, 25.92 W and 41°C; GPU0 remained at 0% with 14,855 MiB allocated to the user's service. This is one bounded kernel launch, not stress testing or a model benchmark.

The first command ran from the wrong current directory and could not open the relative PTX path. The harness reads the module before creating a context, so the failed attempt performed no CUDA context or kernel operation. The test passed after rerunning from its fixture directory; the setup correction is retained in the evidence bundle.

This validates basic CC7.0 Driver API/JIT/launch behavior and one simple PTX operation. It does not establish compatibility of `shared/kernels.ptx`, project model inference, or Qwen4 support. P2.8 must first define a model-backed Qwen3 slice with an instruction-floor audit and independent parity oracle before adding inference kernels.

**Evidence:** [raw validation and build command](evidence/2026-12-08-p2-7-volta-smoke/). Source SHA-256 values are recorded in `validation.log`: C harness `f0aa0efb941cfa3e4aa046dd532044bfc43e6abd20fa0a5cbebba22b3a52909c`; PTX `5f46795d6001f35d1d2d842a3ea308b4b49a49e56267bfa546ea73b67a96161e`.
