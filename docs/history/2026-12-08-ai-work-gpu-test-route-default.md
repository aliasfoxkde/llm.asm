# AI-assisted work record — generic GPU test route audit

- **Date:** 2026-12-08 UTC
- **Task IDs:** P2.13e
- **Start commit:** `c7c300e`
- **Finding:** `gpu-test` did not apply a device visibility filter; Driver API ordinal 0 could select hosted GPU0 on T5500.
- **Change:** added `GPU_TEST_DEVICE`, defaulted it to the GPU1 UUID route, and documented explicit selection for other compatible hosts and the sm_80/V100 incompatibility.
- **Tools:** `rg`, `sed`, GNU Make dry-run, docs checks, SSH/`nvidia-smi` evidence from the same GPU1 UUID route audit.
- **Repository skills applied:** `hardware-inventory`, `task-execution`, `docs-maintenance`.
- **Validation:** Make dry-run shows the expected UUID; no unsupported sm_80-on-Volta execution was attempted.
- **Limitations:** no PTX arithmetic test was run by this task; P2.13 remains partial.
- **Implementation commit:** `d1b0028` (`fix(gpu): pin generic PTX tests to GPU1`), pushed to the authorized branch.
