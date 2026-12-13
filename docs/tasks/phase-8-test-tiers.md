# Test tiers and fixture policy (P8.5)

**Status:** policy. Defines the test tiers, their fixture/hash requirements and
run costs, and maps every major Make test target to exactly one tier. The
default PR lane (P8.3/P8.4) is bounded and deterministic; heavier tiers are
explicit and never run silently in the hardware-free lane.

Tier membership is derived from the [Make-target inventory](../tools/make-target-inventory.md)
(P8.2), so a target's class and device flag determine its tier. Regenerate the
inventory after adding targets and re-check the mapping.

## Tiers

| Tier | Contents | Fixture / hash requirement | Run cost | Where it runs |
|---|---|---|---|---|
| **T0 fast unit/oracle** | `unit-oracle`, `docs`, `meta`, `quality`, `source-build` classes; no model, no device | None (synthetic inputs, in-repo oracles) | seconds–minutes | every PR (`make cpu-regression`) |
| **T1 model-backed CPU slice** | `model-backed` class, `device_affecting=false` | Pinned model revision + SHA-256 (see below); small slice, bounded tokens | minutes | scheduled / on-demand CPU host |
| **T2 end-to-end CPU** | `integration` class on CPU (full runtime, synthetic inference) | Pinned model revision + SHA-256 | minutes–tens of minutes | scheduled / on-demand CPU host |
| **T3 hardware GPU** | `hardware-only` class (GPU/CUDA/PTX/Volta, remote host) | GPU lock + `CUDA_VISIBLE_DEVICES` pinning; driver/protocol version recorded | minutes–hours; contention-sensitive | authorized GPU host only; never in the PR lane |
| **T4 long quality/performance** | `performance` class + long sweeps | Pinned fixtures; thermal/power state recorded | hours | authorized host, explicit user authorization |

Rules:
- A target maps to **exactly one** tier. The inventory class + device flag is
  the single source of truth; do not maintain a second hand-edited mapping.
- The default PR lane is **T0 only**. T1–T4 are explicit and must be invoked
  deliberately; they must never run silently in the hardware-free lane.
- Hardware-only (T3) work is skipped explicitly in CI and cannot pass as
  "tested" without a GPU host (P8.4).
- Any tier that downloads a model must pin the revision and verify SHA-256
  before use; an unpinned or unverified fixture is a policy violation.

## Fixture hashes

Model fixtures are pinned the same way as CI model fetches
(`scripts/ci_fetch_model.sh`): a Hugging Face revision plus a SHA-256 per
artifact. The pinned hashes live in the fetch script and the CI cache key, so
changing a model or converter changes the key. Tier runs must record the
fixture revision and SHA-256 in their validation manifest (P8.6).

Current pinned CPU fixtures (from `scripts/ci_fetch_model.sh`):

| Fixture | Revision | SHA-256 |
|---|---|---|
| Qwen3-0.6B tokenizer | `main` (pinned in script) | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| Qwen3-0.6B config | pinned in script | `660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd` |
| Qwen3-1.7B config | pinned in script | `1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197` |

Synthetic (no-download) fixtures used by T0/T2 oracle tests are generated
in-repo and carry no external hash; their determinism is enforced by the
oracle comparison, not a fixture hash.

## Target → tier mapping

The mapping is generated from the inventory, not hand-maintained. To list the
targets in each tier, filter the inventory JSON by class and device flag:

- **T0:** class in `{unit-oracle, docs, meta, quality, source-build}`.
- **T1:** class `model-backed` and `device_affecting=false`.
- **T2:** class `integration` and `device_affecting=false`.
- **T3:** `device_affecting=true` (any class).
- **T4:** class `performance`.

Counts at the time of writing (399 public rule targets; regenerate from
`docs/tools/make-target-inventory.json` after Makefile changes):

| Tier | Class basis | Count |
|---|---|---:|
| T0 | unit-oracle 32 + docs 1 + meta 4 + quality 23 + source-build 73 | 133 |
| T1 | model-backed (CPU) | 221 |
| T2 | integration (CPU) | 9 |
| T3 | hardware-only | 24 |
| T4 | performance | 12 |

The default PR lane (`make cpu-regression`) runs a bounded T0 subset: the
safe-dispatch gate, CPU feature/gate checks, math/safe-math oracles, Q4/Q8
scalar+threadpool kernels, Q4 dequant, tensor metadata, bounded-search bounds
and docs-check. It is deterministic and hardware-free.
