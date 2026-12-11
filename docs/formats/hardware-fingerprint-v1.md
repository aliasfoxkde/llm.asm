# Hardware fingerprint v1

**Status:** stable schema for autotune cache keys; it does not certify that a backend is safe or supported.

The [JSON Schema](hardware-fingerprint-v1.schema.json) records one target's CPU, memory/NUMA, each GPU, PCIe link evidence, peer access, toolchain, backend versions and one project build. Golden samples are [Fedora](../history/evidence/2026-12-08-p4-1-hardware-fingerprint-fedora.json) and [T5500](../history/evidence/2026-12-08-p4-1-hardware-fingerprint-t5500.json); both are normalized from the linked P0 inventories and P1.437 benchmark manifests.

## Fingerprint calculation

Serialize the `hardware` object as UTF-8 JSON with lexicographically sorted object keys, no insignificant whitespace, and non-ASCII characters left unescaped. `fingerprints.hardware_sha256` is SHA-256 of those bytes. The hardware object includes CPU identity/topology/ISA, physical memory and NUMA layout, GPU identity/compute capability/VRAM/PCIe capability/BAR1/NVLink inventory. It excludes host alias, OS/kernel, capture time, current link speed, current utilization, temperature, clocks, memory use, power draw and configured power limit. Time-varying GPU readings are carried separately in `runtime_observations`, which is explicitly excluded from both fingerprints; benchmark manifests remain the authoritative source for run conditions.

Serialize `{"hardware_sha256": <hardware digest>, "system_software": {"os": <system.os>, "kernel": <system.kernel>}, "execution_environment": <execution_environment object>}` with the same canonical JSON procedure. `fingerprints.environment_sha256` is SHA-256 of that representation. This deliberately includes OS/kernel, compiler/tool versions, GPU peer-access observations, backend driver/runtime versions, per-backend project commit, tree state, flags and artifact digests. A driver, peer capability, toolchain or binary change therefore invalidates environment-specific calibration without changing the hardware digest.

PCIe values retain separate device-reported maximum, host-port capability and observed negotiated link. Preserve disagreements and use `null` with source evidence when a field was not measured. Do not infer peer access for a single-GPU host; represent the matrix as empty. Compute capability is the runtime-observed major/minor value, not a marketing generation. ISA is the feature set verified usable by the process, including OS vector-state checks where applicable.

The examples contain dated observations and may be stale as a current runtime inventory. Fingerprints identify cache dependencies; they do not imply an idle GPU, physical safety clearance, backend runtime support, or a valid performance baseline. Refresh the inventory on the actual host before calibration. Keep dynamic conditions such as utilization, memory pressure, power and thermal readings in the associated benchmark manifest.
