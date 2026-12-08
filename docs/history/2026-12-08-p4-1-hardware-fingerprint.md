# P4.1 — Versioned hardware and execution-environment fingerprints

**Generated:** 2026-12-08 18:34 UTC  
**Result:** P4.1 schema and two golden examples pass deterministic validation.

The v1 JSON Schema covers CPU identity and runtime ISA, core topology, RAM and NUMA, every GPU's UUID/PCI identity/compute capability/VRAM/BAR1, three separate PCIe link values, NVLink, directional peer access, toolchain, backend driver/runtime versions, and separate project build identity/artifact hashes for each backend. Unknown values remain `null`; the schema does not equate hardware visibility with backend support.

Two canonical fingerprints support selective cache invalidation:

- `hardware_sha256` hashes the stable `hardware` projection.
- `environment_sha256` hashes that hardware digest plus OS/kernel and the full execution-environment object, including peer-access observations, toolchain, backend versions and project build identity.

The static Fedora RTX 5060 Ti sample preserves the observed Gen4 x8 negotiated link and Gen5 x16 host-port capability. The T5500 sample records both V100s, Gen2 x16 observed links, Gen3 x16 host-port capability, and bidirectional peer-access capability. Dynamic link, memory, utilization, temperature and power readings are kept in a separate un-hashed `runtime_observations` field. Backend records carry their own builds so CPU operator and CUDA executable/module fingerprints cannot be conflated. These are dated inventory examples, not current availability or safety attestations. The T5500 power/carrier gate and Fedora occupied-GPU gate remain unchanged.

Validation: `python3 scripts/test_hardware_fingerprint.py` passed six tests, including Draft 2020-12 schema validation, canonical digest stability, change invalidation, source evidence existence and both golden files. JSON parsing and `git diff --check` passed. The examples derive from [Fedora inventory](evidence/2026-12-04-fedora-manifest.json), [Fedora PCIe/GPU inventory](evidence/2026-12-04-fedora-p2-2-gpu-inventory.json), [T5500 inventory](evidence/2026-12-04-t5500-manifest.json), [T5500 PCIe/GPU inventory](evidence/2026-12-04-t5500-p2-2-gpu-inventory.json), and the [T5500 CPU benchmark build manifest](evidence/2026-12-07-p1-437-t5500-manifest.json).

This task defines cache identity only. It does not implement automatic hardware discovery, capability filtering, calibration, profiling or runtime selection. See [schema rules](../formats/hardware-fingerprint-v1.md), [schema](../formats/hardware-fingerprint-v1.schema.json), [Fedora golden](evidence/2026-12-08-p4-1-hardware-fingerprint-fedora.json), and [T5500 golden](evidence/2026-12-08-p4-1-hardware-fingerprint-t5500.json).
