# P1.146 IQ3_S output tensor Q5_K oracle and reader parity

- **Date:** 2026-12-05
- **Tensor:** `output.weight`, shape `[2304, 201024]`, GGML type ID 13 / Q5_K, source offset 11,977,856, payload length 318,422,016 bytes.
- **Independent source oracle:** all 1,809,216 Q5_K blocks match bitwise between the standalone Python decoder and compiled C transcription of the upstream Q5_K formula. Payload SHA256: `f8b3fb908c83a379f7e640661f9b5af1440203ee4c7e6f6f5a81b495c04306a9`; decoded F32 SHA256: `4d333bd4fcbf41be88590d940848aa5f1743c1f1ff354e23c9562937773dc696`.
- **Generic reader:** `GGUF.read_f32` decoded all 463,159,296 values; its F32 hash exactly matches the compiled C oracle hash.
- **Evidence:** [standalone oracle result](evidence/2026-12-05-p1-146-iq3s-output-q5-k-oracle.json), [generic reader parity](evidence/2026-12-05-p1-146-iq3s-output-reader-parity.json), [oracle regression tests](evidence/2026-12-05-p1-146-q5-k-oracle-tests.txt), [docs checks](evidence/2026-12-05-p1-145-146-docs-check.txt), [pinned source model](evidence/2026-12-04-inkling-model-manifest.json).
- **Boundary:** tensor decoding is proven for this source tensor only. No model graph, adapter, top-logit or inference path was run.
- **Next:** P1.147 — run a full local IQ3_S generic-reader inventory sweep, compare source metadata and payload boundaries for all 704 records, and record which decoder outputs have available independent-oracle evidence. No inference.
