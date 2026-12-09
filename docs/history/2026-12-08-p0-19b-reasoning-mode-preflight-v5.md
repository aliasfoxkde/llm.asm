# P0.19b — Protocol v5 reasoning-mode preflight diagnostic

**Date:** 2026-12-08 UTC.  
**Disposition:** no scored items; v5 preflight stopped before cap probing.

The exact pinned b12974 binary loaded each model with CUDA hidden and accepted the warm-up request. The Qwen4 base and Qwen4+Pi-Agent v2 arms, each sent `reasoning_effort=off`, returned `finish_reason=stop`, content `2`, and an empty reasoning field. Warm-up latencies were 15.411 s and 15.526 s; each generated two completion tokens.

Inkling also returned `finish_reason=stop` and content `2`, but its response included 131 reasoning characters (52 completion tokens total) and took 65.728 s. Its `/props` declares reasoning-effort levels `none`, `minimal`, `low`, `medium`, `high`, and `max`; it does not list `off`. The pinned server's handling of `off` disables `enable_thinking` and removes the `reasoning_effort` template variable when `off` is absent from a model's supported list. The Inkling template does not read `enable_thinking`; absent `reasoning_effort`, its template defaults to effort `0.9`. The v5 all-arm preflight correctly rejected this mismatch before the question cap probe or any scored item.

Protocol v6 uses the native zero-effort values exposed by the pinned templates: `off` for the two Qwen4 arms and `none` for Inkling. The Inkling template maps `none` to effort `0.0`. The updated preflight requires a stopped response with final content and records, but does not misclassify, a nonempty reasoning channel. No cap probe or full quality run has started.

Evidence: [preflight disposition](evidence/2026-12-08-p0-19b-reasoning-mode-preflight-v5/p0-19b-reasoning-off-preflight-v5-20261208/preflight_disposition.json), [Qwen4 base properties and warm-up](evidence/2026-12-08-p0-19b-reasoning-mode-preflight-v5/p0-19b-reasoning-off-preflight-v5-20261208/qwen4_iq3_xxs_base/), [Qwen4 adapter properties and warm-up](evidence/2026-12-08-p0-19b-reasoning-mode-preflight-v5/p0-19b-reasoning-off-preflight-v5-20261208/qwen4_iq3_xxs_pi_agent_v2/), [Inkling properties and warm-up](evidence/2026-12-08-p0-19b-reasoning-mode-preflight-v5/p0-19b-reasoning-off-preflight-v5-20261208/inkling_iq3_s_base/), and the pinned server source paths `tools/server/server-common.cpp` and the Inkling `/props` chat template.
