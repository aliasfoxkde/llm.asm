## 2026-12-06 P1.282 update

- P1.282 adds checked baseline-safe scalar F32 row-matvec with overflow/finiteness validation, double accumulation, staged failure-atomic output, and input alias support. Synthetic tests and the catalog-bound `loop_ffn_ctrl_down` capture at slots 29/41 pass; maximum absolute error is 3.26e-6 / 3.05e-6 under 5e-6. ISA audit finds no AVX. Next P1.283 binds gain/forget weights and computes controller gates.
- P1.281 captures normalized concat and ctrl_down output; C RMS input matches bytewise, while ggml dot output comparison remains a bounded (not exact) result. Existing v2 trace preserved bytewise.
- T5500 at `192.168.0.203` remains unreachable (`No route to host`); no current Qwen4/GPU1 baseline can be captured. Do not use a hostname alias.

## 2026-12-06 P1.280 update

- Loop-control matrices are F32: ctrl_down `(4608,64)`/1,179,648 bytes, ctrl_gain and ctrl_forget each `(64,2304)`/589,824 bytes. P1.281 captures the missing normalized concat and 64-value down projection; P1.282 implements the checked scalar matvec.
- Native AVX2/FMA state mix and connected C FFN branch pass the established capture-backed validation. Remaining normalized state, router decisions/weights and recurrent references are still capture-fed. No complete model inference or fresh GPU performance baseline exists.
