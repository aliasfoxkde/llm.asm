# History and work ledger

This folder records durable project changes and AI-assisted work outcomes. It is an audit trail, not a transcript archive.

## What belongs here

- Material architecture and implementation decisions, including superseded decisions.
- Completed milestones and task closures with commit/PR references.
- AI-agent work summaries: objective, task IDs, agent/runtime identifier when known, skills used, tools invoked, outputs changed, tests/evidence and unresolved items.
- Failed experiments worth retaining.

## Rules

- Record facts, not chain-of-thought or hidden deliberation.
- Do not claim an agent/tool/skill was used unless the run record confirms it.
- Link commits, task IDs, raw benchmark artifacts and decisions.
- Keep entries concise and append-only; corrections should be explicit.
- Do not store secrets, personal data, model weights or unrelated private prompts.
- Use [work-log-template.md](work-log-template.md) for substantive agent-run records.

## Index

- [Documentation system restructuring, 2026-12-03](2026-12-03-documentation-system-restructure.md)
- [ARM64 and Android mobile scope planning, 2026-12-04](2026-12-04-arm64-android-mobile-scope.md)
- [P0 source, hardware, model and baseline report, 2026-12-04](2026-12-04-p0-source-hardware-model-baseline.md)
- [P0 topology and tensor cross-check follow-up, 2026-12-04](2026-12-04-p0-followup.md)
- [P2.1 PTX capability inventory, 2026-12-04](2026-12-04-p2-1-ptx-capability-inventory.md)
- [P2.2 GPU discovery diagnostics, 2026-12-04](2026-12-04-p2-2-gpu-discovery.md)
- [P2.3 RTX idle-gate recheck, 2026-12-04](2026-12-04-p2-3-gate-recheck.md)
- [CPU dispatch and quantization regression recheck, 2026-12-04](2026-12-04-cpu-regression-recheck.md)
- [P0.7 physical safety recheck, 2026-12-04](2026-12-04-p0-7-safety-recheck.md)
- [P0.11 Qwen3 CPU baseline follow-up, 2026-12-04](2026-12-04-p0-11-qwen3-cpu-baseline.md)
- [P0.11a T5500 Inkling upstream CPU reference baseline, 2026-12-04](2026-12-04-p0-11-inkling-reference-baseline.md)
- [P0.11c T5500 Inkling base/adapter logit fixtures, 2026-12-04](2026-12-04-p0-11c-inkling-reference-fixtures.md)
- [P0.13a official Inkling IQ3_S tensor metadata cross-check, 2026-12-04](2026-12-04-p0-13a-inkling-iq3s-metadata.md)
- [P1.17 CPU-only Inkling2Loop state-slot reference, 2026-12-04](2026-12-04-p1-17-inkling-loop-state-reference.md)
- [P1.18 CPU-only Inkling cross-pass/controller reference, 2026-12-04](2026-12-04-p1-18-inkling-control-reference.md)
- [P1.19 Inkling loop controller/query tensor contract, 2026-12-04](2026-12-04-p1-19-inkling-loop-tensor-contract.md)
- [P1.20 Inkling GGUF type to `.asmbin` support map, 2026-12-04](2026-12-04-p1-20-inkling-format-map.md)
- [P1.21 metadata-only Inkling layer mapping, 2026-12-04](2026-12-04-p1-21-inkling-layer-mapping.md)
- [P1.22 `.asmbin` topology gap, 2026-12-04](2026-12-04-p1-22-asmbin-topology-gap.md)
- [P1.23 Inkling runtime schema proposal, 2026-12-04](2026-12-04-p1-23-inkling-runtime-schema.md)
- [P1.24 full Inkling tensor-family metadata validation, 2026-12-04](2026-12-04-p1-24-inkling-full-inventory.md)
- [P1.25 GGUF float conversion tests, 2026-12-04](2026-12-04-p1-25-gguf-float-conversion-tests.md)
- [P1.26 GGML Q8_0 synthetic decoder, 2026-12-04](2026-12-04-p1-26-gguf-q8-decoder.md)
- [P1.27 Q8_0 compiled C oracle parity, 2026-12-04](2026-12-04-p1-27-q8-oracle-parity.md)
- [P1.28 Q8_0 split-row repacking, 2026-12-04](2026-12-04-p1-28-q8-row-repacking.md)
- [P1.29 repacked Q8 assembly matmul validation, 2026-12-04](2026-12-04-p1-29-q8-matmul-integration.md)
- [P1.30 single-tensor conversion manifest, 2026-12-04](2026-12-04-p1-30-tensor-conversion-manifest.md)
- [P1.31 actual Inkling Q8_0 tensor decode parity, 2026-12-04](2026-12-04-p1-31-real-q8-tensor.md)
- [P1.32 actual Inkling Q8_0 tensor repack, 2026-12-04](2026-12-04-p1-32-real-q8-repack.md)
- [P1.33 actual Q8 row through assembly matmul, 2026-12-04](2026-12-04-p1-33-real-q8-matmul.md)
- [P1.34 all actual Q8_0 decoder parity, 2026-12-04](2026-12-04-p1-34-all-q8-oracle-parity.md)
- [P1.35 Inkling source format readiness, 2026-12-04](2026-12-04-p1-35-inkling-format-readiness.md)
- [P1.36 Inkling CPU path readiness review, 2026-12-04](2026-12-04-p1-36-cpu-path-readiness-review.md)
- [P0.13a official Inkling IQ3_S tensor metadata cross-check, 2026-12-04](2026-12-04-p0-13a-inkling-iq3s-metadata.md)
- [P0.15a Pi adapter upstream CPU reference validation, 2026-12-04](2026-12-04-p0-15a-pi-adapter-reference-validation.md)
- [Inkling2Loop runtime gap and acceptance contract, 2026-12-04](../research/2026-12-04-inkling2loop-runtime-gap.md)
- [GPU gate refresh, 2026-12-04](2026-12-04-gpu-gate-refresh.md)
- [P1.1 safe CPU ISA audit, 2026-12-04](2026-12-04-p1-1-safe-isa-audit.md)
- [P1.2 CPU feature discovery, 2026-12-04](2026-12-04-p1-2-cpu-feature-discovery.md)
- [P1.3 CPU startup ISA gate, 2026-12-04](2026-12-04-p1-3-cpu-startup-gate.md)
- [P1.4 Fedora Q8 CPU affinity baseline, 2026-12-04](2026-12-04-p1-4-fedora-cpu-baseline.md)
- [P1.6 ISA dispatch test progress, 2026-12-04](2026-12-04-p1-6-isa-dispatch-test-progress.md)
- [P1.7 pinned Q4_0 format research, 2026-12-04](2026-12-04-p1-7-q4-0-format-research.md)
- [P1.8 independent Q4_0 reference quantizer, 2026-12-04](2026-12-04-p1-8-q4-0-reference.md)
- [P1.9 versioned tensor metadata implementation, 2026-12-04](2026-12-04-p1-9-metadata-progress.md)
- [P1.10 standalone Q4_0 AVX2 kernel, 2026-12-04](2026-12-04-p1-10-q4-0-avx2-kernel.md)
- [P1.5a safe-backend boundary audit, 2026-12-04](2026-12-04-p1-5-safe-backend-audit.md)
- [P1.5b1 baseline-safe scalar math slice, 2026-12-04](2026-12-04-p1-5b1-scalar-math.md)
- [P1.5b2 scalar transcendental and RoPE helpers, 2026-12-04](2026-12-04-p1-5b2-transcendentals-rope.md)
- [P1.5b3 scalar argmax and sampling, 2026-12-04](2026-12-04-p1-5b3-scalar-selection.md)
- [P1.5c scalar Q8 matmul and scale decoding, 2026-12-04](2026-12-04-p1-5c-scalar-q8.md)
- [P1.5d1 startup, serving and syscall scalar SSE conversion, 2026-12-04](2026-12-04-p1-5d1-scalar-sse.md)
- [P1.5d2 transformer scalar SSE conversion, 2026-12-04](2026-12-04-p1-5d2-transformer-scalar.md)
- [P1.5d3 scalar attention primitives, 2026-12-04](2026-12-04-p1-5d3-scalar-attention.md)
- [P1.5d4a scalar Q8 threadpool integration, 2026-12-04](2026-12-04-p1-5d4a-scalar-threadpool.md)
- [P1.5d4b/c safe CPU inference path, 2026-12-04](2026-12-04-p1-5d4b-safe-inference.md)
- [P1.5e1 safe scalar dispatch, 2026-12-04](2026-12-04-p1-5e1-safe-dispatch.md)
- [DOC.12 documentation audit, 2026-12-04](2026-12-04-doc-12-documentation-audit.md)
- [P0 T5500 inventory follow-up, 2026-12-04](2026-12-04-p0-t5500-inventory-followup.md)
- [P1.5e2 T5500 scalar Q8 baseline, 2026-12-04](2026-12-04-p1-5e2-t5500-baseline.md)
- [P1.6 final ISA dispatch coverage, 2026-12-04](2026-12-04-p1-6-final-dispatch.md)
- [P1.11 baseline-safe scalar Q4_0 fallback, 2026-12-04](2026-12-04-p1-11-q4-0-scalar-fallback.md)
- [P1.12a mixed Q4_0/Q8_0 export metadata, 2026-12-04](2026-12-04-p1-12a-mixed-export.md)
- [P1.12b mixed Python reference loading, 2026-12-04](2026-12-04-p1-12b-python-reference.md)
- [P1.12c assembly Q4 metadata validation, 2026-12-04](2026-12-04-p1-12c-assembly-metadata.md)
- [P1.12d1 Q4_0 threadpool dispatch, 2026-12-04](2026-12-04-p1-12d1-q4-threadpool.md)
- [P1.12d2 descriptor lookup and format grouping, 2026-12-04](2026-12-04-p1-12d2-descriptor-lookup.md)
- [P1.12d3a v3 Q8 descriptor dispatch, 2026-12-04](2026-12-04-p1-12d3a-v3-q8-dispatch.md)
- [P1.12d3b Q4 embedding and LM-head paths, 2026-12-04](2026-12-04-p1-12d3b-q4-embedding-head.md)
- [P1.12e production v3 Q4 inference, 2026-12-04](2026-12-04-p1-12e-production-matrix.md)
- [P1.13 Q4 quality gate blocker, 2026-12-04](2026-12-04-p1-13-quality-gate-blocker.md)
- [P1.13 Qwen3 BF16/Q8/Q4 quality screen, 2026-12-04](2026-12-04-p1-13-qwen3-quality-report.md)
- [P1.14 matched Qwen3 CPU quantization benchmark, 2026-12-04](2026-12-04-p1-14-qwen3-cpu-benchmark.md)
- [DOC.10 automated documentation validation, 2026-12-04](2026-12-04-doc-10-automated-validation.md)
- [Work log template](work-log-template.md)
- [P1.37 Inkling source-backed execution contract, 2026-12-04](2026-12-04-p1-37-inkling-execution-contract.md)
- [AI-assisted P1.37 work record, 2026-12-04](2026-12-04-ai-work-p1-37.md)
- [P1.38 Inkling global tensor mapping, 2026-12-04](2026-12-04-p1-38-inkling-global-tensors.md)
- [AI-assisted P1.38 work record, 2026-12-04](2026-12-04-ai-work-p1-38.md)
- [P1.39 complete Inkling tensor metadata contract, 2026-12-04](2026-12-04-p1-39-full-tensor-contract.md)
- [AI-assisted P1.39 work record, 2026-12-04](2026-12-04-ai-work-p1-39.md)
- [P1.40 isolated IQ4_NL decoder, 2026-12-04](2026-12-04-p1-40-iq4-nl-decoder.md)
- [AI-assisted P1.40 work record, 2026-12-04](2026-12-04-ai-work-p1-40.md)
- [P1.41 actual IQ4_NL tensor parity, 2026-12-04](2026-12-04-p1-41-actual-iq4-nl-tensor.md)
- [AI-assisted P1.41 work record, 2026-12-04](2026-12-04-ai-work-p1-41.md)
- [P1.42 all actual IQ4_NL tensor parity, 2026-12-04](2026-12-04-p1-42-all-iq4-nl-tensors.md)
- [AI-assisted P1.42 work record, 2026-12-04](2026-12-04-ai-work-p1-42.md)
- [P1.43 IQ4_NL reader integration, 2026-12-04](2026-12-04-p1-43-iq4-nl-reader-integration.md)
- [AI-assisted P1.43 work record, 2026-12-04](2026-12-04-ai-work-p1-43.md)
- [P1.44 standalone Q4_K decoder, 2026-12-04](2026-12-04-p1-44-q4-k-decoder.md)
- [AI-assisted P1.44 work record, 2026-12-04](2026-12-04-ai-work-p1-44.md)
