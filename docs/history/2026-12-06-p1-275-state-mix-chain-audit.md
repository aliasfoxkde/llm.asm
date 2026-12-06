# P1.275 state-mix chain audit

## Result

The C computed state mixture was composed through the C controller, RMS, and learned FFN norm weight at later-pass slots 29 and 41. Every stage remains close to its pinned capture, but none is byte-identical. Maximum absolute errors are:

| Slot | Mix | Controller | RMS | Weighted activation |
|---:|---:|---:|---:|---:|
| 29 | 3.8147e-6 | 7.6294e-6 | 5.7220e-6 | 7.1526e-7 |
| 41 | 1.9073e-6 | 7.6294e-6 | 3.8147e-6 | 1.4305e-6 |

The existing FFN branch verifier requires bytewise equality between its activation input and the pinned gate/up capture. That gate is not satisfied, so the audit stops before projection and does not alter or bypass the parity requirement. The full operator chain compiles in the baseline-safe mode and passes the no-AVX audit.

## Evidence

- [Machine-readable validation](evidence/2026-12-06-p1-275-validation.json)
- [Build record](evidence/2026-12-06-p1-275-build.txt)
- [Quality record](evidence/2026-12-06-p1-275-quality.txt)
- [Reproducible audit](../../scripts/audit_inkling_state_mix_chain.py)

## Next atomic task

P1.276 — inspect the pinned upstream CPU score, softmax, and weighted-reduction implementation for this graph; build a small deterministic reference reproducing its operation order and compare each intermediate bytewise. Change the state-mix kernel only if source-backed arithmetic explains the observed drift. Keep the FFN projection-input gate unchanged until upstream parity is demonstrated.
