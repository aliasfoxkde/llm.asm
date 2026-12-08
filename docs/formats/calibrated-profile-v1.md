# First-run calibration and measured profile v1

`scripts/first_run_calibration.py` runs a fixed, bounded set of probes for the existing Qwen3 Q8_0 runtime. It validates each CPU/GPU candidate through the P4.3 capability filter before launching any candidate. A GPU probe also requires an explicit UUID, named physical gate and non-blocking exclusive lock; its child process receives only that UUID in `CUDA_VISIBLE_DEVICES`.

The command emits `calibration.json`, `profile.json` and one raw log per probe. The result is tied to model, hardware/runtime fingerprint, binary hashes, source commit, fixed prompt, thread counts, context, candidate measurements and time budget. It refuses to overwrite an existing output directory. Repeats use medians and ranges; a profile is produced only when repeated outputs are stable. A GPU candidate is selectable only when its generated tokens match the CPU candidate. Otherwise the best repeatable CPU candidate is recommended.

The profile is `manual` and opt-in. It is a measured starting point, not an automatically applied runtime setting or an `Automatic` mode. The command probes only the configured Qwen3 model and explicitly listed CPU thread counts plus one supported GPU setting. It does not search all settings, measure model quality, sample live power/temperature telemetry, test concurrent workloads, or run Qwen4/Inkling. Refresh hardware observations and pass current physical gate state before each GPU calibration.

The schemas are [profile v1](calibrated-profile-v1.schema.json) and [calibration result v1](first-run-calibration-v1.schema.json). A T5500 example and its raw evidence are linked from the [P4.4 report](../history/2026-12-08-p4-4-first-run-calibration.md).
