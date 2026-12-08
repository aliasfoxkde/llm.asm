# Automatic runtime workflow v1

`llm.asm.automatic-runtime-v1` is the final summary emitted by `scripts/automatic_runtime.py`. The command runs the bounded calibration, deterministic profile recommendation, and provenance-checked runtime runner in sequence. It writes the exact calibration output and per-stage records into a new caller-selected directory. `--plan-only` stops before launching inference; execution is the default.

Before calibration, the command verifies that the supplied config names the exact model file/hash, then derives the requested context and output cap from its CLI arguments. GPU calibration performs the live preflight defined by P4.4a before starting and before each GPU probe. The runtime runner then revalidates profile provenance and fresh live CPU/GPU state before the selected inference request. GPU execution uses the shared lock, exact device UUID, and configured power limit. Failures preserve completed stage evidence in the newly created output directory and do not proceed to later stages.

This workflow only supports existing runtime capabilities. It does not add Qwen4 or Inkling support, change power settings, provide continuous telemetry, or remove physical qualification gates. This format is a result summary; it does not itself authorize execution or certify hardware safety.
