# P4.4b — Bounded settling for post-probe GPU telemetry

## Result

The shared live GPU check now queries the selected UUID's compute-process list on every sample. A present compute process rejects immediately. When no process exists but utilization or memory remains above the idle threshold, it performs at most four additional checks at 500 ms intervals, then fails closed if the device is still busy. This handles short telemetry residue after a just-completed probe without waiting indefinitely or accepting persistent use.

The trigger was a real T5500 calibration: GPU1 probe 1 completed, then a point-in-time sample reported 66% utilization with 0 MiB and no persistent process. The next probe was rejected. GPU1 returned to 0 MiB/0% immediately afterward. After adding the bounded settling window, the full P5.3d run passed all three GPU repeats and application; all four calibration live checks and the runner check passed. The short run also recorded a 16% immediate post-run utilization sample with 0 MiB, then 0% after two seconds. This behavior is captured in the [P5.3d evidence](evidence/2026-12-08-p5-3d-automatic-runtime/).

## Validation

- `python3 scripts/test_runtime_config_live.py` — 7 tests passed: idle success, identity/cap checks, immediate active-process rejection, transient settling, persistent-busy timeout, and missing power-limit rejection.
- `make test-runtime-config` — passed.
- `make test-first-run-calibration` — passed.
- `make test-automatic-runtime` — passed, including target evidence checks.
- `make docs-check` and `git diff --check` — passed.

The settle allowance is at most two seconds of repeated point-in-time observation. It does not qualify the PSU/carrier/cabling, change the 150 W limit, or permit stress/dual-GPU activity; P0.7 remains open.
