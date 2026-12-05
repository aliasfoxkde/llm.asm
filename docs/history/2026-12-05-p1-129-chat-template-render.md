# P1.129 pinned Inkling chat-template render

- **Date:** 2026-12-05
- **Assets:** tokenizer and `chat_template.jinja` fetched in memory from Inkling revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`; both hashes/sizes matched the pinned manifest.
- **Renderer:** Hugging Face Transformers 5.2.0 `PreTrainedTokenizerFast.apply_chat_template`; tokenizer backend `tokenizers` 0.22.2.
- **Input:** one user message, `What is 1 + 1?`; `add_generation_prompt=true`; `reasoning_effort="high"`.
- **Result:** deterministic 136-character rendered prompt, SHA256 `1f2a1e532da9b9c34891d7791a2773f70f1a050c9191ddb7315e9f10b3377bbb`, encoded to 23 token IDs. The HF `apply_chat_template(tokenize=True)` IDs exactly matched direct encoding of the rendered text using the pinned tokenizer.
- **Behavior found:** toggling `add_generation_prompt` left the rendered text and token IDs unchanged. The pinned template does not reference that variable and emits no assistant prefix for this single-user-message input. Callers must not assume generic ChatML generation-prefix behavior.
- **Validation:** `python3 scripts/test_verify_inkling_chat_template.py` — 3 offline tests passed. The live pinned-asset render passed. No model inference was run.
- **Evidence:** [render and token IDs](evidence/2026-12-05-p1-129-chat-template-render.json), [explicit context](evidence/2026-12-05-p1-129-chat-template-context.json), [verifier](../../scripts/verify_inkling_chat_template.py), [tests](../../scripts/test_verify_inkling_chat_template.py), [pinned tokenizer metadata](evidence/2026-12-05-p1-124-tokenizer-fixture-validation.json), [Transformers chat-template API](https://huggingface.co/docs/transformers/chat_templating).
- **Limitations:** this compares two paths within the pinned HF tokenizer/template stack. It is not an independent llama.cpp template-render comparison, full conversation/tool-path coverage, Inkling runtime support, or a quality result. No GPU was used.

## Next

P1.130 — resolve pinned Inkling end-of-turn/EOS token IDs and stop semantics against GGUF metadata and upstream runtime source; keep missing metadata fail-closed.
