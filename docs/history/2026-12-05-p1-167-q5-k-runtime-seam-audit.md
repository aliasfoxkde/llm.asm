# P1.167 Q5_K projection runtime integration seam audit

## Finding

P1.166 proves the numeric output projection against pinned upstream; it does not establish a compatible production path in `llm.asm`. The project currently has a Qwen3-specific `.asmbin` runtime. Adding a Q5_K matmul alone would not load the 704-tensor Inkling2Loop model or execute its loop/state semantics.

## Source map

- [`scripts/asmbin_metadata.py`](../../scripts/asmbin_metadata.py#L14-L73) recognizes F32, Q8_0 (two split-scale layouts) and Q4_0 only. Its descriptor table has fixed Qwen3 tensor IDs (`embedding`, attention projections, MLP projections, final norm and LM head). There is no Q5_K type/layout or Inkling tensor-family descriptor contract.
- [`shared/transformer.asm`](../../shared/transformer.asm#L37-L91) selects SAFE_CPU scalar Q8_0/Q4_0 or AVX2 Q8_0/Q4_0 paths. The V3 model-header path validates a canonical Qwen3 inventory and the matmul dispatcher branches only on the current Q8/Q4 precision values ([metadata gate](../../shared/transformer.asm#L737-L750), [matmul dispatch](../../shared/transformer.asm#L1702-L1741)).
- [`shared/threads.asm`](../../shared/threads.asm#L348-L418) distributes the existing Q8_0 and Q4_0 row matmuls; the Q4 wrapper reuses the common thread-pool path ([Q4 wrapper](../../shared/threads.asm#L537-L550)). No Q5_K×Q8_K runtime kernel entry point exists.
- [`scripts/gguf_q5_k.py`](../../scripts/gguf_q5_k.py#L10-L32) decodes bounded GGUF Q5_K rows into Python FP32 arrays. P1.164–P1.166 C code is a test/reference oracle, not a runtime loader or dispatch implementation.
- The pinned Inkling model inventory has 704 tensors; its 24 physical layers expand into 48 logical visits around a three-pass loop, separate pass state, custom attention/short convolution and MoE. See the [Inkling2Loop runtime gap](../research/2026-12-04-inkling2loop-runtime-gap.md) and [model manifest](evidence/2026-12-04-inkling-model-manifest.json).

## Decision and scope

Do not bolt a Q5_K head kernel onto the Qwen3 forward path and describe Inkling as supported. First define the model input and runtime contract: whether Inkling should use a new versioned container or a GGUF-backed runtime path; how its 704 tensors and loop-expanded logical topology are described; which features must reject closed; and how the contract is tied to tokenizer, template and adapter metadata. This is a design prerequisite, not approval to change the file format.

## Evidence and validation

The seam map was checked against the current Python descriptor schema, assembly validation/dispatch, thread-pool routines, Q5_K reference reader and source-backed model/runtime evidence. `make docs-check` and `git diff --check` pass. No runtime source or on-disk format was changed.

**Next:** P1.168 — implement one portable scalar Q5_K×Q8_K assembly row operator with a C harness and actual-row parity. The broader isolated-GGUF/sidecar architecture contract is already specified in P1.140; the operator remains separate from model loading and graph wiring.
