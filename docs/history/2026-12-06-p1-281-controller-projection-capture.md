# P1.281 controller projection capture

## Result

The pinned reference capture now accepts an optional third output path for a controller projection sidecar. Its original control v2 output is unchanged bytewise. The sidecar records the normalized controller concat and `loop_ffn_ctrl_down` output at recurrent state slots 29 and 41, with graph ancestry checked from the gain/forget projections back through the shared down projection and RMS-normalized concat.

The normalized input is independently reconstructed from P1.263 `mixed_cur` and `message` values. The pinned graph normalizes each 2,304-element concat row separately; the baseline-safe C RMS implementation reproduces all 36,864 values per visit bytewise.

The down projection uses catalog-bound F32 weights `blk.11.loop_ffn_ctrl_down.weight`, shape `(4608,64)`, 1,179,648 bytes, offset 6,005,489,792, payload SHA256 `f4a4ad6d74b0da5d5ba0eb722a52a3776c8de2dd11a4ccb21698cb1afe67abb2`. The reference output and standalone pinned `ggml_vec_dot_f32` differ slightly: maximum absolute difference is `3.7551e-6` at slot 29 and `3.4571e-6` at slot 41. The verifier enforces a fixed `5e-6` absolute bound. This is not bytewise parity and the record does not claim it.

## Evidence

- [Machine-readable validation](evidence/2026-12-06-p1-281-validation.json)
- [Compressed projection sidecar](evidence/2026-12-06-p1-281-controller-projection.tsv.gz)
- [Build and capture command](evidence/2026-12-06-p1-281-build.txt)
- [Quality checks](evidence/2026-12-06-p1-281-quality.txt)
- [Verifier](../../scripts/verify_inkling_control_projection_capture.py)
- [Pinned capture source](../../scripts/reference/inkling_ffn_control_capture.cpp)

## Boundary

Only the controller input/output boundary was captured. The branch continues to rely on captured state/mix inputs and gate/message values. This is not full Inkling inference, a GPU run, or a throughput baseline. T5500 at `192.168.0.203` remains unreachable.
