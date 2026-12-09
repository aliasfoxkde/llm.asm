# P1.225 post-control FFN RMS validation

## Scope

Captured the post-control FFN RMS input/output at state slots 11, 29 and 41 from the pinned upstream CPU reference and independently checked RMS normalization along the 2,304-element embedding dimension.

## Method and result

- Capture source: `scripts/reference/inkling_ffn_norm_capture.cpp`; verifier: `scripts/verify_inkling_ffn_norm_capture.py`.
- Upstream revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- The selected fourth `norm-{slot}` callback at each visit is F32 RMS_NORM. Input/output shapes are `[2304,8,1,1]`; the captured epsilon is `1e-6`.
- Independent F64 RMS maximum absolute errors: slot 11 `1.637e-6`, slot 29 `1.569e-6`, slot 41 `2.386e-6`, all below `5e-4`.
- Slots 29 and 41 normalization inputs match the P1.223 captured control outputs bitwise.
- To avoid ggml buffer reuse and unbounded activation retention, the capture snapshots a bounded rolling window of recent candidate tensors. The initial experiment that only began capture after callback selection missed the earlier input evaluation and was discarded.

## Boundary and next work

This validates the RMS operation before learned FFN norm-weight multiplication. It does not validate weighted normalization, FFN/MoE, full generation, quality, performance, GPU, or hybrid scheduling. Next: P1.226, capture and validate the learned FFN norm-weight multiplication at slots 11/29/41.
