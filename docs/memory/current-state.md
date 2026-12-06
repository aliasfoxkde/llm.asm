## 2026-12-06 P1.285 update

- P1.285 computes layer-11 state mix, controller RMS concat, ctrl_down/gain/forget gates, and controller output, then feeds it through C RMS, catalog-bound FFN norm weighting, and the established CPU FFN branch. Controller input/output, RMS, and weighted values match bytewise at slots 29/41. Downstream 192-route projection/aggregation/convolution and recurrent replay/state gates pass for 55,296 projection inputs. Next P1.286 audits remaining state-stack/message inputs.
- P1.284 found `GGML_LLAMAFILE=ON` selects pinned `tinyBLAS` for batched F32 matmul. Its 8-lane AVX2/FMA arithmetic was reproduced in the runtime-dispatched matvec; scalar fallback remains validated.
- T5500 at `192.168.0.203` remains unreachable (`No route to host`); no fresh Qwen4/GPU1 baseline can be captured. Do not use a hostname alias.
- This is a connected CPU branch, not full Inkling inference or a performance baseline. Normalized state stack/message and later routing/recurrent inputs remain capture-fed.
