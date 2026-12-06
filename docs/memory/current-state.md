## 2026-12-06 P1.283 update

- P1.283 binds layer-11 down/gain/forget F32 matrices from the verified catalog and computes gates with the checked scalar matvec and `tanhf`. Gate max absolute error at slots 29/41 is 5.85e-6 / 4.71e-6 and 4.70e-6 / 3.35e-6 under a fixed 6e-6 bound; outputs are not bitwise equal. Next P1.284 feeds computed gates into the C controller and validates downstream output.
- P1.282 adds checked baseline-safe scalar F32 row-matvec with overflow/finiteness validation, double accumulation, staged failure-atomic output, and input alias support. Synthetic tests and catalog-bound ctrl_down visits pass; ISA audit finds no AVX.
- P1.281 captures normalized concat and ctrl_down output; C RMS input matches bytewise, while ggml dot output comparison remains bounded (not exact). Existing v2 trace preserved bytewise.
- T5500 at `192.168.0.203` remains unreachable (`No route to host`); no current Qwen4/GPU1 baseline can be captured. Do not use a hostname alias.

## 2026-12-06 P1.280 update

- Loop-control matrices are F32: ctrl_down `(4608,64)`/1,179,648 bytes, ctrl_gain and ctrl_forget each `(64,2304)`/589,824 bytes. P1.281 captures the missing normalized concat and 64-value down projection; P1.282 implements matvec and P1.283 composes the gate projections.
- Native AVX2/FMA state mix and connected C FFN branch pass established capture-backed validation. Normalized state, routing decisions/weights and recurrent references remain capture-fed. No complete model inference or fresh GPU performance baseline exists.
