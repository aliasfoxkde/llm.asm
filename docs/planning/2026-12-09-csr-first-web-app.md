# CSR-first web application plan

**Status:** planning only; framework and provider not selected.

## Purpose

Build a zero-install browser app whose UI/client logic runs on the user's device. It is useful without account, mandatory backend or locally compiled executable. It supports benchmark exploration and explicit local/remote inference connection, plus selected browser inference.

This is a secondary WebOS access mode. Full WebOS deployment is bootable installation from ISO; browser does not own host OS, drivers, device scheduler or privileged filesystem.

## Components

| Component | Location | Responsibility |
|---|---|---|
| Static shell | CDN/static host or WebOS image | UI assets |
| CSR UI/domain | Browser or WebOS shell | navigation, settings, chat, local state |
| Inference worker | Browser worker | WebGPU/WASM inference and timing |
| Local daemon | Installed OS/WebOS | native providers, sessions, queue/API |
| Remote provider | User-selected server | explicit remote inference |
| Optional metadata service | Future | account/sync/submission if justified |

## Framework

Rust/WASM is a candidate for shared domain/UI logic, not a hard rule. Evaluate Rust CSR frameworks (Leptos/Yew/Dioxus) and thin TypeScript browser host. Compare CSR without mandatory server, toolchain/maintenance, accessibility/mobile, bundle/startup, routing/forms/charts, workers/WebGPU, tests and reproducible builds. Existing WebOS uses React/Vite; compare re-use versus separate Rust/WASM via a small POC.

## Providers

- Local native: explicit pairing to headless service or installed WebOS.
- Browser WebGPU: separate WGSL provider; probe device/features/limits/memory.
- Browser WASM: CPU fallback with SIMD/optional threads.
- Remote: explicit endpoint and disclosure that prompts leave device.

Do not promise NASM/PTX inside browser.

## Worker and data lifecycle

UI thread renders; workers own inference/benchmark/model parse. Use typed versioned messages, request IDs, session revision, progress, cancel and deadlines. Bound workers/memory. Recover UI state on worker/device failure.

Use OPFS/IndexedDB/Cache API with SHA-256. Identify artifacts by digest. Preflight quota, show download size, integrity-check writes, support resumable writes only with atomic commit, and expose cache usage/deletion. Browser persistence may be evicted.

## Security

HTTPS; real adapter/device feature detection. COOP/COEP for supported threaded WASM, strict CSP, pinned deps. No automatic localhost scan. Pair after user action/native confirmation with short-lived token, loopback binding, origin/CSRF checks and least privilege. Keep filesystem/admin/install/device policy out of browser scope. Remote and telemetry disclosure explicit.

## UX and release gates

No forced login. Show selected provider/device, limits, context/memory estimate and fallback. Distinguish Browser WebGPU, Browser WASM, Local Native, Installed WebOS and Remote. Responsive mobile. Downloads show size/progress/cancel/hash/storage. CSR works with no backend; local pairing tested; browser matrix passes; workers cancel/recover; small model passes quality parity on one WebGPU and one WASM target; unsupported browsers retain UI utility; privacy/security review signs off. Browser benchmarks stay separate from native.
