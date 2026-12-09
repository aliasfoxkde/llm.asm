# P1.58 focused GGUF reader/conversion regression

- **Date:** 2026-12-04
- **Status:** complete; 27 focused regression tests passed.
- The selected tests cover F32/F16/BF16 and Q8_0 reads, Q8_0 oracle/repack behavior, IQ4_NL/Q4_K/Q5_K/Q6_K generic readers, tensor-conversion manifest checks, and asmbin export metadata.
- No model inference or benchmark was run; this is compatibility test evidence for the reader/conversion support surfaces.

## Verification

From `scripts/`:

```sh
python3 -m unittest test_gguf_float_read test_q8_0_upstream_oracle test_repack_gguf_q8_0 test_gguf_iq4_nl_reader test_gguf_q4_k_reader test_gguf_q5_k_reader test_gguf_q6_k_reader test_tensor_conversion_manifest test_asmbin_export_metadata
```

Result: 27 tests passed. See the [captured output](evidence/2026-12-04-p1-58-focused-reader-regression.txt).

**Next:** P1.59 runs actual IQ4_NL, Q4_K and Q5_K tensor payloads through the generic reader and compares their output hashes with existing oracle evidence.
