# P1.359 — BF16 batch API production reachability audit

## Finding

`inkling_bf16_project_batch` is implemented and benchmarked but is not called by a supported inference command. A repository-wide search over C/C++/assembly source finds exactly one invocation: the P1.358 benchmark harness. The declaration and definition are the only other occurrences.

## Source trace

- The only invocation is [`inkling_bf16_projection_cache_bench.c`](../../scripts/reference/inkling_bf16_projection_cache_bench.c#L58-L63), whose purpose is comparative timing and fixture validation.
- The API definition is [`inkling_bf16_runtime.c`](../../shared/inkling_bf16_runtime.c#L202-L205). Its runtime library is built only as projection test/benchmark libraries in [`Makefile`](../../Makefile#L430-L438) and [`Makefile`](../../Makefile#L487-L495); the generic NASM AVX2 path is likewise only linked into that test library.
- The current inference executable enters `model_init` from [`main.asm`](../../01-qwen3-inference/main.asm#L425-L429), then executes the Qwen3 path in [`transformer.asm`](../../shared/transformer.asm#L1055-L1065). Neither source refers to this BF16 API or the Inkling runtime library.
- The Inkling catalog is metadata-only and explicitly initializes `runtime_executable = False` and `payloads_read = False` in [`inkling_tensor_views.py`](../../scripts/inkling_tensor_views.py#L38-L46). No production GGUF loader, catalog-to-typed-view owner, model graph scheduler, or layer-0 projection callback joins that catalog to the C operator.

## Result

This closes the reachability audit, not runtime integration. The NASM AVX2 optimization is validated only as a low-level CPU operator and is exercised by dedicated test/benchmark binaries. The currently supported inference command remains the Qwen3 `.asmbin` path; no Inkling model-level AVX2 or throughput claim is supported.

## Evidence and scope

Source-verified by repository-wide `rg -n 'inkling_bf16_project_batch\('` over `*.c`, `*.h`, `*.asm`, and `*.cpp`, plus the production-entry, Make target, and catalog contract inspection linked above. No inference, payload reads, or GPU work was run. P1.360 should specify and test the smallest production-safe boundary before connecting any graph.
