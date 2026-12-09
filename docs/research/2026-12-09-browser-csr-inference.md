# Browser CSR, WebAssembly and WebGPU inference feasibility

**Reviewed:** 2026-12-09. **Status:** research only; no llm.asm browser runtime/app implemented.

## Executive summary

A CSR browser app is feasible as a zero-install front end, benchmark explorer, settings/client UI and optional local-inference surface. Selected models can execute in browser through WebGPU or WASM CPU providers.

Separate three concepts:
1. Browser UI runs client-side.
2. Browser inference uses browser-compatible WASM/WebGPU providers with separate kernels/builds.
3. Native inference uses a separately installed local engine (or future installed WebOS) that the user explicitly pairs.

The existing NASM/CUDA PTX executable cannot simply be embedded in a browser. PTX is not a browser compute format. WebGPU needs WGSL/provider kernels; WASM needs its own build, memory and ABI contract.

## Reference projects

- [WebLLM](https://github.com/mlc-ai/web-llm): WebGPU inference, workers/Service Worker and browser model cache.
- [wllama](https://github.com/ngxson/wllama): llama.cpp WASM binding, CPU/WebGPU hybrid direction, GGUF, workers and OPFS caching.
- [webgpu-bench](https://github.com/abhijitramesh/webgpu-bench): real-browser WebGPU benchmark/compatibility reference.
- [LocalMode Bench](https://localmode.dev/docs/bench): cross-browser result records.
- [WebAssembly Component Model](https://component-model.bytecodealliance.org/): component interface model usable in browser, standalone runtime and OS embeddings.

These are references, not an instruction to fork or choose a framework before a conformance POC.

## Constraints

### WebGPU
- Requires secure context and is not available in all widely-used browsers. Request adapter/device and query features/limits; user-agent detection is insufficient.
- Creation can fail or expose tiered limits. Capture capability/failure without invasive device fingerprinting.
- Browser GPU memory/buffer limits can be lower than physical VRAM. Use conservative fit estimates and recoverable allocation failure.
- Compute runs in workers; support cancellation, device loss, restart and session recovery.
- Separate WGSL provider with its own layouts, memory and correctness tests.

### WASM
- WASM uses bounded linear memory; effective limits depend on runtime/build.
- WASM SIMD is separate from AVX2/NEON and needs independent compilation and dispatch.
- Threads/shared memory commonly need cross-origin isolation, COOP/COEP and working CORS/CORP across all resources.
- Keep single-thread fallback. Worker count is measured, not equal to logical CPU count by default.

### Storage
- Use OPFS, IndexedDB or Cache API, not localStorage, for model artifacts.
- Browser storage is normally best-effort and can be evicted. Persistent storage is a user-aware request, not a hard universal guarantee.
- Identify artifacts by digest, not filename. Preflight storage, show size, integrity-check, expose cache usage/deletion.
- No model/prompt/output/trace uploads by default.

## Browser provider order

1. WebGPU when adapter/device/features/limits/memory fit.
2. WASM SIMD with threads when supported and cross-origin isolated.
3. WASM SIMD/scalar single-thread.
4. Explicit local Native / Direct Host or installed WebOS pairing.
5. User-selected remote API, visibly indicating prompts leave the device.

WebGPU will not always be faster than CPU. Remote is never a hidden fallback.

## CSR architecture

Static assets can be on CDN/Pages; navigation, dashboards, filters and preferences run client-side. No mandatory backend for initial use. Inference/model parsing/benchmarks run in workers. Keep UI/domain/provider independent. Rust/WASM is a candidate for shared domain logic with thin TypeScript browser API layer. Choose framework after measuring accessibility, mobile, startup/bundle, routing, charts/tables, worker integration and maintainability. Same UI may run inside WebOS and call system services, while browser mode remains sandboxed.

## Security

Serve HTTPS; test actual adapter/device creation. Use COOP/COEP for threaded shared-memory variants. Strict CSP and pinned dependencies. No localhost scanning. Pair only by user action/native confirmation with short-lived token, loopback bind, allowed origin, CSRF checks, request limits and least privilege. Keep management APIs (filesystem, device policy, install/update) outside browser scope. Remote and telemetry disclosures explicit.

## Browser benchmark data

Record browser/version, OS/device, reported GPU adapter/features/limits, WASM/WebGPU build hash, cross-origin isolation, worker count, cache/storage state, model digest, memory budget, tab visibility and browser lifecycle. Separate download, cold/warm load, prefill, decode, TTFT, UI responsiveness and worker overhead. Record OOM/device-loss/fallback. Browser results do not join native cohorts.

## Sources

- [MDN WebGPU API](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API).
- [MDN GPUAdapter](https://developer.mozilla.org/en-US/docs/Web/API/GPUAdapter).
- [MDN Storage quotas/eviction](https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria).
- [W3C WebAssembly core specification](https://www.w3.org/TR/wasm-core/).
- [Bytecode Alliance Component Model/WASI](https://component-model.bytecodealliance.org/).
- [WebLLM](https://github.com/mlc-ai/web-llm), [wllama](https://github.com/ngxson/wllama), [webgpu-bench](https://github.com/abhijitramesh/webgpu-bench).

**Decision:** plan CSR and browser inference separately. The UI remains useful where browser inference is unavailable.
