# P1.441 persistent route-pool evidence

This directory preserves two 140-sample T5500 matrices comparing per-stage spawn/join with pinned persistent route workers on the same P1.437 bundle.

- `manifest.json`, `raw/`: first seven-pair matrix.
- `repeat-2-manifest.json`, `repeat-2-raw/`: independent repeated matrix.
- `repeat-summary.json`: aggregate paired stage and subprocess-wall results across both runs.
- `runner.bin`, `runner-source-p1-441.c`, `source-sha256.txt`, `remote-staged-hashes.txt`, `build-and-host.txt`: measured binary, immutable source snapshot, bundle, build and host identity.
- `smoke-check.txt`: two-worker parity checks for both modes.
- `pool-error-shutdown.txt`: invalid-bundle fault injection after pool startup; failure was fail-closed and left no benchmark process.
- `remote-matrix-command.txt`, `remote-repeat-2-command.txt`, host snapshots and stdout/stderr files: execution records and resource observations.

The pool was faster for this fixed operator slice in both runs, but remains opt-in in the benchmark harness. No full-model or production scheduling claim follows from these files.
