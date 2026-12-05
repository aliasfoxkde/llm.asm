# P1.145 Verified bounded Inkling tensor-payload reads

- **Date:** 2026-12-05
- **Result:** `VerifiedTensorPayloads` hashes the complete source file in bounded blocks, validates its exact pinned size and SHA256, checks file identity remains stable, then reads requested tensor-relative ranges in bounded chunks without decoding or conversion.
- **Artifact:** downloaded the immutable IQ3_S GGUF outside the repository to `/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11,425,259,648 bytes). Its SHA256 is `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`, matching the model manifest.
- **Actual read:** `output.weight` (GGML type 13, offset 11,977,856, payload 318,422,016 bytes) sampled 4,194,304 raw bytes in 262,144-byte chunks. The sample SHA256 from the API matches independent `dd | sha256sum` output.
- **Validation:** 11 deterministic tests cover chunk assembly, hash/size/range rejection, source mutation, and non-decoding behavior. The P1.146 continuation additionally validates actual Q5_K oracle and generic-reader parity. Python compilation and docs checks pass.
- **Evidence:** [actual bounded read](evidence/2026-12-05-p1-145-actual-raw-payload-range.json), [independent sample hash](evidence/2026-12-05-p1-145-independent-sample-hash.txt), [tests](evidence/2026-12-05-p1-145-tensor-view-tests.txt), [source file manifest](evidence/2026-12-04-inkling-model-manifest.json).
- **Boundary:** the model file is outside Git. No full model load, decode, conversion or inference occurred in P1.145.
- **Next:** P1.147 — run a full local IQ3_S generic-reader inventory sweep; do not infer graph or model execution from tensor coverage.
