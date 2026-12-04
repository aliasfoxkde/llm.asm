# P0.15a — Pi LoRA adapter upstream CPU reference validation

- **Date/time:** 2026-12-04, 22:11–22:21 UTC
- **Task IDs:** P0.15a complete for upstream adapter loading/inference; `llm.asm` adapter support remains unimplemented
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `fc69876`
- **End commit:** baseline evidence commit to be recorded in the final handoff
- **Agent/runtime:** Codex CLI client; exact model/runtime identifier unknown.
- **Skills:** repository `hardware-inventory`, `benchmarking`, `task-execution`, and `docs-maintenance` were read and applied.
- **Tools:** SSH, `curl`, `sha256sum`, CMake, `llama-completion`, `/usr/bin/time`, `sensors`, `nvidia-smi`, SCP.
- **Scope:** validate whether the pinned GGUF Pi LoRA can load and participate in bounded CPU inference in the pinned upstream reference runtime on the actual T5500.

## Result

The 26,752,000-byte adapter at repository revision `610e917bb610be98cbfd0873ad1f28c56775cea5` matched SHA-256 `cb4e8974357f1014b161a57533e6aca626fcc55a0f4300ef61c08d671bbb78dc`. Upstream llama.cpp v1.1.0 commit `171527522610996f5f0acf12334e185156ca8f44` built the CPU `llama-completion` tool with SSE4.2 and no AVX, CUDA or Vulkan. A one-thread, greedy, 512-context run with a four-token prediction cap and zero GPU layers exited 0 after loading the IQ3_S base plus the adapter and evaluating the prompt. A separate verbose run explicitly reported **192 LoRA tensors loaded**. The bounded completion emitted three decode tokens (`The user`), with 23 prompt tokens at 0.24 tok/s and decode at 0.23 tok/s. Peak RSS was 11,419,256 KiB; wall time was 119.82 seconds; no swap was used. Both V100 memory readings were unchanged at approximately 14.8 GiB allocated by pre-existing `llama-server` processes.

Attempt 1 using the default chat-template path failed before generation with `this custom template is not supported, try using --jinja`; its peak RSS was 44,683,452 KiB, without swap use, and the raw failure/resource report are preserved. Attempt 2 enabled `--jinja` and completed with peak RSS 11,419,256 KiB. The runtime warned that `special_eos_id` is not in `special_eog_ids`. The model and adapter are from distinct GGUF repositories, and the adapter identifies the original model checkpoint as its base; this check applies it to the quantized IQ3_S conversion, not the original full-precision checkpoint.

See the [machine-readable run manifest](evidence/2026-12-04-t5500-inkling-pi-adapter-reference.json), [successful raw output](evidence/2026-12-04-t5500-inkling-adapter-completion.txt), [explicit 192-tensor adapter load proof](evidence/2026-12-04-t5500-inkling-pi-adapter-loader-proof.txt), [initial template failure](evidence/2026-12-04-t5500-inkling-adapter-attempt1.txt), and [resource report](evidence/2026-12-04-t5500-inkling-adapter-completion-time.txt).

## Limits and next task

This proves upstream adapter loading plus bounded CPU inference only. The generated fragment is not a quality or usefulness pass; no adapter-vs-base comparison, original-checkpoint comparison, semantic test, full regression, Fedora run, GPU run, or `llm.asm` implementation was tested. P0.7 remains blocked by unresolved physical safety and active V100 memory use; P0.10/P2.3 remain blocked by RTX occupancy. Next: P0.11b — specify an `llm.asm` Inkling2Loop implementation and validation contract before implementation; keep GPU safety gates closed.
