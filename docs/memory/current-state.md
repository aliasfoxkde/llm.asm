## 2026-12-06 P1.281 update

- P1.281 adds optional layer-11 controller projection capture for normalized concat and ctrl_down output at slots 29/41; existing v2 trace remains bytewise unchanged. C RMS reproduces the 4,608-value controller input bytewise. Catalog-bound F32 ctrl_down comparison against pinned `ggml_vec_dot_f32` has maximum absolute error 3.7551e-6 / 3.4571e-6 under a 5e-6 bound; it is not exact. No full runtime/GPU/performance claim. Next P1.282: checked baseline-safe F32 row-matvec.
- T5500 at `192.168.0.203` remains unreachable (`No route to host`); no current Qwen4/GPU1 baseline can be captured. Do not use a hostname alias.

## 2026-12-06 P1.280 update

- Loop-control matrices are F32: ctrl_down `(4608,64)`/1,179,648 bytes, ctrl_gain and ctrl_forget each `(64,2304)`/589,824 bytes. P1.281 captures the missing normalized concat and 64-value down projection; P1.282 is next.
- Native AVX2/FMA state mix and the connected C FFN branch pass the existing capture-backed validation. Remaining normalized state, router decisions/weights and recurrent references are still capture-fed. No complete model inference or fresh GPU performance baseline exists.
