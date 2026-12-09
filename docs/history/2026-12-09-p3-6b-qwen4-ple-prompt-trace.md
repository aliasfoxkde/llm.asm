# P3.6b.2 — Qwen4 PLE prompt-prefill row trace

**Captured:** 2026-12-09, T5500 at `192.168.0.203`  
**Result:** the pinned upstream Qwen4 runtime produced the chat template and tokenized a 32-token prompt on CPU. The project reference contract converted those exact token IDs into 512 Qwen4 PLE row accesses. This closes the prompt-trace derivation subtask only.

## Capture and derivation

The T5500 checkout was upstream `ggml-org/llama.cpp` commit `72a780e6a6b5e64aee96379f67765760003d7948`. The CPU-only server used `CUDA_VISIBLE_DEVICES=''`, `-ngl 0`, one generation thread, context 512 and one slot. It loaded the pinned ISTA Qwen4 IQ3_XXS first shard (SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`) and served `/apply-template` and `/tokenize` on loopback. The rendered prompt is the single user message `What is 19 + 23?`, with the model's Qwen4 system and assistant-generation prefix.

The 32 IDs returned by `/tokenize` exactly matched the same checkout's `llama-tokenize --ids --no-bos` output. For each token, `scripts/qwen4_ple_contract.py` follows the pinned `qwen4exp.cpp` ordering: current token, newest prior token, next prior token; missing or EOS history is padded with PLE EOS 248044. It applies the source's unsigned 64-bit XOR-multiply hash and the pinned 16 head ranges. The tensor begins at GGUF byte 192, so 31 of the 488 unique rows straddle a 4 KiB file-page boundary. The resulting trace contains **512 row reads**, **488 unique rows**, **519 distinct source pages**, and **131,072 requested row bytes** (124,928 bytes across unique rows).

The server was CPU-only and did not execute inference or read the n-gram tensor rows. GPU snapshots before and after were identical: GPU0 remained at 14,889 MiB / 0% (hosted service untouched); GPU1 remained at 0 MiB / 0%. The CPU server shut down after tokenization. See the [trace manifest](evidence/2026-12-09-p3-6b-qwen4-ple-trace/manifest.json), [token IDs](evidence/2026-12-09-p3-6b-qwen4-ple-trace/p3-ple-tokenized.json), [derived row accesses](evidence/2026-12-09-p3-6b-qwen4-ple-trace/row-access-trace.json), and [upstream row-construction source excerpt](evidence/2026-12-09-p3-6b-qwen4-ple-trace/upstream-ple-row-construction.cpp.txt).

## Validation and limits

- `make test-qwen4-ple` passed the C row-extraction test, baseline/no-AVX ISA audit, pinned upstream-derived hash vector, and trace history/EOS checks.
- Python bytecode compilation and JSON parsing passed; a deterministic verifier confirmed all 512 rows are in table bounds and recomputed the unique-row/page counts.
- `make build/test_pinned_staging_cuda` and `scripts/audit_isa.py --no-avx` passed for the preceding P3.6b.1 benchmark source. This trace has not yet been run through the CUDA mapped-read benchmark.
- No PLE table payload was fetched, mapped, registered or staged. There is no inference callback trace, generated-token history, layer/reuse trace, cache hit rate, timing result or `llm.asm` Qwen4 execution.

P3.6b remains partial. Next work is a trace-driven, bounded T5500 GPU1 mapped-read comparison using these row IDs, followed by a real inference-callback trace only if a source-safe capture seam can be established. RTX remains gated by P0.10; sustained/dual-GPU work remains gated by P0.7.
