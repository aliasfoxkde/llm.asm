# P1.253 — SITU/down-projection seam audit

P1.252's SITU output is already in the exact activation contract consumed by
the IQ4_NL dispatcher. P1.242 independently proves the same 8-token × 8-route
activations and selected expert IDs match the P1.185 route capture bitwise at
layer-11 visits 11, 29 and 41.

The pinned down tensor `blk.11.ffn_down_exps.weight` is IQ4_NL type 20 with
shape `[1152,2304,128]`. The upstream CPU `MUL_MAT_ID` activation contract is
Q8_0 (P1.179). `inkling_iq4_nl_dispatch_project` accepts the rank-3 expert
payload and token-major F32 activations, groups routes, quantizes each active
route to Q8_0, executes per-expert IQ4_NL rows and scatters to token-major,
route-major output slots. Inactive `-1` routes remain zero.

The remaining bounded validation is to feed P1.252 C-produced SITU values and
P1.231 IDs through this dispatcher against actual layer-11 weights and compare
all output slots to P1.240/P1.185. This remains an operator chain, not a model
loader or graph runtime.

**Evidence:** [P1.242 bridge](2026-12-06-p1-242-situ-down-projection-bridge.md),
[P1.179 activation contract](evidence/2026-12-05-p1-179-iq4-nl-q8-0-source-contract.txt),
[dispatcher API](../../shared/inkling_iq4_nl_dispatch.h), and
[tensor inventory](evidence/2026-12-05-p1-122-inkling-tensor-role-map.json).

**Met. Next:** P1.254 — compose the actual IQ3_XXS gate/up, SITU and IQ4_NL
down-projection C operators across the three captured visits.
