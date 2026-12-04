# P0.11c — deterministic Inkling reference token/logit fixtures

- **Date/time:** 2026-12-04, 22:36–22:42 UTC
- **Task IDs:** P0.11c complete for upstream base and Pi-adapter fixtures; P0.11 remains blocked for `llm.asm` runtime and full target/GPU coverage
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `bdfb8a3`; fixture source was uncommitted during reference runs and is pinned by SHA-256 in the manifest
- **End commit:** pending
- **Skills:** repository `hardware-inventory`, `benchmarking`, `task-execution`, and `docs-maintenance`
- **Tools:** SSH/SCP to T5500, GNU C++ 13.3, pinned llama.cpp C API, `/usr/bin/time`, `sha256sum`, `cmp`, `nvidia-smi`
- **Scope:** preserve a deterministic CPU-only top-k logits oracle for the pinned IQ3_S base and Pi-LoRA adapter before any Inkling runtime implementation.

## Result

Added [the fixture dumper](../../scripts/reference/inkling_logits_fixture.cpp), compiled against llama.cpp v1.1.0 commit `171527522610996f5f0acf12334e185156ca8f44`, and ran it on the actual T5500 with one CPU thread, `n_gpu_layers=0`, context 128 and batch 16. It tokenizes the fixed plain-text prompt `What is 1 + 1?`, records the exact eight input token IDs, and writes top-16 logits plus deterministic greedy choices for the prompt and up to three decode positions. Both the base and adapter use the same token IDs and produce greedy IDs `[220, 17, 196976]`.

The base run took 48.32 seconds and peaked at 11,323,344 KiB RSS. The Pi-LoRA run took 49.02 seconds and peaked at 11,371,220 KiB RSS. Neither used swap. Each run was repeated independently; both base TSVs and both adapter TSVs were byte-identical. The model and adapter hashes matched their pinned artifacts. The adapter is tested only against the IQ3_S conversion, not the original full-precision base.

The fixture is a parity oracle, not quality evidence. It does not validate the `llm.asm` runtime or support claims. The two V100s remained at 0% utilization with 14,893/14,855 MiB allocated by existing processes; the fixture did not call a GPU API or alter those processes.

## Evidence

- [Machine-readable fixture manifest](evidence/2026-12-04-t5500-inkling-logits-fixtures.json)
- [Base top-k logits and token fixture](evidence/2026-12-04-t5500-inkling-base-topk.tsv)
- [Pi-adapter top-k logits and token fixture](evidence/2026-12-04-t5500-inkling-pi-adapter-topk.tsv)
- [Pinned model and adapter manifest](evidence/2026-12-04-inkling-model-manifest.json)
- [Runtime source and binary hashes](evidence/2026-12-04-t5500-inkling-build-runtime.txt)

## Tests and limitations

- The initial compile attempts exposed two pinned-build details: public `llama.h` also requires the adjacent `ggml/include` path, and this build is linked through its `libllama.so` path rather than the short `-llama` linker name. Both were corrected; the final compile and link succeeded. It emits deprecation warnings because this v1.1.0 header still exposes the single-batch `llama_decode` bridge; no warnings were promoted to errors.
- Both inference invocations exited 0; adapter loading/application and subsequent decode succeeded.
- `cmp` passed for two independent base outputs and two independent adapter outputs.
- `make docs-check` and `git diff --check` passed after documentation updates.
- No semantic task, full-quality comparison, `llm.asm` run, Fedora Inkling run, or GPU run was performed.

P0.7 remains blocked by unverified V100 SXM2 carrier/power/cooling integration and occupied V100 memory. P0.10/P2.3 remain blocked by RTX occupancy. P0.11 remains open because `llm.asm` has no Inkling2Loop path and full supported-target regression has not been established.

**Next atomic task:** P0.13a — cross-check the official pinned IQ3_S GGUF tensor metadata with a generic GGUF reader. The existing 724-tensor cross-check is for the separate IQ3_XS artifact; the installed Python reader cannot parse IQ3_S type ID 42.
