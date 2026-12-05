# P1.197 — Role-bound C convolution dispatch

- **Date:** 2026-12-05
- **Result:** complete; scalar convolution now exposes a checked role-derived slice descriptor and apply API.
- **API:** `inkling_conv_slice_init` derives offset/count from role plus validated K/V and embedding widths; `inkling_conv_apply_slice` revalidates descriptor geometry before applying the existing scalar transition. Dynamic taps are accepted only for K/V roles.
- **Pinned layer-5 geometry:** K `[0,1024)`, V `[1024,2048)`, attention output `[2048,4352)`, FFN output `[4352,6656)`. Invalid roles, forged offsets, unsupported dynamic taps, zero dynamic heads, invalid dimensions and arithmetic overflow reject.
- **Model validation:** P1.192, P1.193, P1.194 and both P1.196 traces were rerun through the new C API. C-derived slices equal the Python P1.195 planner; model output errors remain within the prior declared tolerances. The five JSON results set `role_bound_c_dispatch: true`.
- **Tests:** scalar/operator C suite plus no-AVX audit passed; static verifier 4/4 and dynamic verifier 5/5 passed; `make docs-check` and `git diff --check` passed after recording this report.
- **Evidence:** [C dispatch tests](evidence/2026-12-05-p1-197-convolution-dispatch-tests.txt), [five model-backed validations](evidence/2026-12-05-p1-197-model-dispatch-validation.txt), [verifier tests](evidence/2026-12-05-p1-197-verifier-tests.txt), [documentation checks](evidence/2026-12-05-p1-197-docs-check.txt), and [validation JSONs](evidence/2026-12-05-p1-192-validation.json).
- **Boundary:** the role-bound descriptor does not own the graph visit or state slot. It validates role/offset geometry only; full Inkling graph execution and runtime support remain gated.
- **Next:** P1.198, bind graph visit identity and state slot to the convolution slice in one checked descriptor.
