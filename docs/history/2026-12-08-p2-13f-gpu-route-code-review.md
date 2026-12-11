# P2.13f GPU route guard code review

**Review baseline:** branch `planning/inkling-cpu-quant-hybrid-autotune`, HEAD `747def9`; production guard introduced by `1948297`. **Scope:** Volta `gpu_init`, the visible-device selector defaults and the related runbook/tests. This is a focused review, not an audit of every CUDA call site.

## Findings

No verified defect found in the reviewed route contract.

- The sole production `gpu_init` call is in `shared/transformer.asm`. In a `GPU_VOLTA` build, device count is queried immediately after successful `cuInit`; any visible count other than one exits before `cuDeviceGet`, context retention, context binding or PTX module load. CUDA errors use the existing checked error path.
- With exactly one visible device, the code selects visible ordinal 0, checks the CC7 minimum and only then retains the primary context and loads the module. This relies on CUDA visibility filtering to establish physical identity; the production binary is not hardwired to a T5500 PCI bus address.
- `GPU_VOLTA_DEVICE` defaults to the T5500 GPU1 UUID, `GPU_TEST_DEVICE` inherits that default, and the Volta Make recipes apply the selector under the shared exclusive lock. The runbook also uses the UUID and explicitly warns that the binary's ambiguity guard does not replace UUID selection.
- T5500's production guard harness previously rejected the unfiltered two-device route before context/module setup; the UUID-pinned Q8 operator oracle passed. A fresh read-only Driver API probe found `cuInit=100` (`CUDA_ERROR_NO_DEVICE`) when no device was visible, while the GPU1 UUID exposed exactly one device. GPU0 remained at 14,855 MiB / 0%; GPU1 remained at 0 MiB; lock was released.

The explicit `GPU_VOLTA_DEVICE=...` override and direct binary launch can intentionally select another single visible device. This is documented configurability, not a violation of the route contract; T5500 operators must use the documented UUID. No code change was warranted.

## Verification and limits

- Inspected the guard implementation, its only production call site, all GPU Volta device-selector Make recipes, route documentation and P2.13f evidence.
- Existing hardware evidence includes unfiltered two-device rejection and UUID-pinned operator/model runs. Fresh no-device/one-device visibility probe is [captured here](evidence/2026-12-08-p2-13f-route-review/visibility-probe.txt).
- The bounded current-source PTX functional rerun is in the [P2.7 report](2026-12-08-p2-7-volta-current-source-rerun.md). No throughput, Qwen4/Inkling support, RTX support or full P2.13 reliability coverage is claimed.
