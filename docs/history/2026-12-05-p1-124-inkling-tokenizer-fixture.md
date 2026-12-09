# P1.124 Inkling tokenizer/template fixture validation

- **Date:** 2026-12-05
- **Status:** complete for pinned asset identity, plain-prompt tokenization, and Jinja syntax parsing.
- **Assets:** fetched in process memory from `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. `tokenizer.json` matched 26,178,678 bytes and SHA256 `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`; `chat_template.jinja` matched 6,868 bytes and SHA256 `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`. Neither file was retained.
- **Tokenization:** HF `tokenizers` 0.22.2 produced `[1775, 149884, 220, 16, 196986, 220, 16, 30]` for `What is 1 + 1?` with special-token setting enabled, exactly matching the pinned upstream llama.cpp fixture.
- **Template:** Jinja 3.1.6 parsed the exact template with a syntax-only extension recognizing Transformers' `{% generation %}` / `{% endgeneration %}` block. The template was not rendered.
- **Verification:** `python3 scripts/test_inkling_tokenizer_fixture.py` — 4 offline tests passed; remote immutable-revision asset verification passed; `make docs-check` passed.
- **Evidence:** [machine-readable result](evidence/2026-12-05-p1-124-tokenizer-fixture-validation.json), [offline tests](evidence/2026-12-05-p1-124-tokenizer-tests.txt), [verifier](../../scripts/verify_inkling_tokenizer_fixture.py), [tests](../../scripts/test_inkling_tokenizer_fixture.py), [upstream base/adapter fixture](2026-12-04-p0-11c-inkling-reference-fixtures.md).
- **Limitations:** this is tokenizer/template preflight only. No template render, chat turn, `llm.asm` model load/inference, adapter behavior, quality assessment, or performance benchmark was run.

## Next

P1.125 evaluates whether a tokenizer/template CLI seam can be added independently of the unsupported Inkling model graph/runtime. P1.61 remains blocked by T5500 network reachability; GPU safety gates remain closed.
