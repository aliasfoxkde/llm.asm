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
- [P2.3 RTX baseline gate refresh, 2026-12-05](2026-12-05-p2-3-gate-refresh.md)
- [AI-assisted P2.3 gate refresh record, 2026-12-05](2026-12-05-ai-work-p2-3.md)
- [2026-12-05 validation follow-up](2026-12-05-validation-followup.md)
- [AI-assisted 2026-12-05 follow-up record](2026-12-05-ai-work-followup.md)
- [P1.120 IQ3_XXS Q2_0 reader parity, 2026-12-05](2026-12-05-p1-120-q2-0-iq3xxs-reader-parity.md)
- [AI-assisted P1.120 work record, 2026-12-05](2026-12-05-ai-work-p1-120.md)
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
- [P1.45 actual Q4_K tensor parity, 2026-12-04](2026-12-04-p1-45-actual-q4-k-tensor.md)
- [AI-assisted P1.45 work record, 2026-12-04](2026-12-04-ai-work-p1-45.md)
- [P1.46 all actual Q4_K tensor parity, 2026-12-04](2026-12-04-p1-46-all-q4-k-tensors.md)
- [AI-assisted P1.46 work record, 2026-12-04](2026-12-04-ai-work-p1-46.md)
- [P1.47 Q4_K reader integration, 2026-12-04](2026-12-04-p1-47-q4-k-reader-integration.md)
- [AI-assisted P1.47 work record, 2026-12-04](2026-12-04-ai-work-p1-47.md)
- [P1.48 standalone Q5_K decoder, 2026-12-04](2026-12-04-p1-48-q5-k-decoder.md)
- [AI-assisted P1.48 work record, 2026-12-04](2026-12-04-ai-work-p1-48.md)
- [P1.49 actual Q5_K tensor parity, 2026-12-04](2026-12-04-p1-49-actual-q5-k-tensor.md)
- [AI-assisted P1.49 work record, 2026-12-04](2026-12-04-ai-work-p1-49.md)
- [P1.50 all actual Q5_K tensor parity, 2026-12-04](2026-12-04-p1-50-all-q5-k-tensors.md)
- [AI-assisted P1.50 work record, 2026-12-04](2026-12-04-ai-work-p1-50.md)
- [P1.51 Q5_K reader integration, 2026-12-04](2026-12-04-p1-51-q5-k-reader-integration.md)
- [AI-assisted P1.51 work record, 2026-12-04](2026-12-04-ai-work-p1-51.md)
- [P1.52 standalone Q6_K decoder, 2026-12-04](2026-12-04-p1-52-q6-k-decoder.md)
- [AI-assisted P1.52 work record, 2026-12-04](2026-12-04-ai-work-p1-52.md)
- [P1.53 actual Q6_K tensor parity, 2026-12-04](2026-12-04-p1-53-actual-q6-k-tensor.md)
- [AI-assisted P1.53 work record, 2026-12-04](2026-12-04-ai-work-p1-53.md)
- [P1.54 all actual Q6_K tensor parity, 2026-12-04](2026-12-04-p1-54-all-q6-k-tensors.md)
- [AI-assisted P1.54 work record, 2026-12-04](2026-12-04-ai-work-p1-54.md)
- [P1.55 Q6_K generic reader integration, 2026-12-04](2026-12-04-p1-55-q6-k-reader-integration.md)
- [AI-assisted P1.55 work record, 2026-12-04](2026-12-04-ai-work-p1-55.md)
- [P1.56 actual Q6_K generic-reader parity, 2026-12-04](2026-12-04-p1-56-q6-k-reader-actual-tensor.md)
- [AI-assisted P1.56 work record, 2026-12-04](2026-12-04-ai-work-p1-56.md)
- [P1.57 all actual Q6_K generic-reader parity, 2026-12-04](2026-12-04-p1-57-q6-k-reader-all-tensors.md)
- [AI-assisted P1.57 work record, 2026-12-04](2026-12-04-ai-work-p1-57.md)
- [P1.58 generic GGUF reader regression, 2026-12-04](2026-12-04-p1-58-reader-regression.md)
- [AI-assisted P1.58 work record, 2026-12-04](2026-12-04-ai-work-p1-58.md)
- [P1.59 actual quant generic-reader parity, 2026-12-04](2026-12-04-p1-59-quant-reader-actual-tensors.md)
- [AI-assisted P1.59 work record, 2026-12-04](2026-12-04-ai-work-p1-59.md)
- [P1.60 Fedora CPU-only Qwen3 baseline refresh, 2026-12-04](2026-12-04-p1-60-fedora-baseline-gate.md)
- [AI-assisted P1.60 work record, 2026-12-04](2026-12-04-ai-work-p1-60.md)
- [P1.61 T5500 SAFE_CPU baseline connectivity blocker, 2026-12-04](2026-12-04-p1-61-t5500-connectivity-blocker.md)
- [AI-assisted P1.61 work record, 2026-12-04](2026-12-04-ai-work-p1-61.md)

- [P1.62 standalone IQ3_S decoder, 2026-12-04](2026-12-04-p1-62-iq3-s-decoder.md)
- [AI-assisted P1.62 work record, 2026-12-04](2026-12-04-ai-work-p1-62.md)
- [P1.63 actual IQ3_S tensor parity, 2026-12-04](2026-12-04-p1-63-actual-iq3-s-tensors.md)
- [AI-assisted P1.63 work record, 2026-12-04](2026-12-04-ai-work-p1-63.md)
- [P1.64 IQ3_S generic reader integration, 2026-12-04](2026-12-04-p1-64-iq3-s-reader-integration.md)
- [AI-assisted P1.64 work record, 2026-12-04](2026-12-04-ai-work-p1-64.md)
- [P1.65 actual IQ3_S tensor parity through generic reader, 2026-12-04](2026-12-04-p1-65-iq3-s-reader-actual-tensors.md)
- [AI-assisted P1.65 work record, 2026-12-04](2026-12-04-ai-work-p1-65.md)
- [P1.66 standalone IQ3_XXS decoder, 2026-12-04](2026-12-04-p1-66-iq3-xxs-decoder.md)
- [AI-assisted P1.66 work record, 2026-12-04](2026-12-04-ai-work-p1-66.md)
- [P1.67 actual IQ3_XXS tensor parity, 2026-12-04](2026-12-04-p1-67-iq3-xxs-actual-tensors.md)
- [AI-assisted P1.67 work record, 2026-12-04](2026-12-04-ai-work-p1-67.md)
- [P1.68 IQ3_XXS generic reader integration, 2026-12-04](2026-12-04-p1-68-iq3-xxs-reader-integration.md)
- [AI-assisted P1.68 work record, 2026-12-04](2026-12-04-ai-work-p1-68.md)
- [P1.69 actual IQ3_XXS reader parity, 2026-12-04](2026-12-04-p1-69-iq3-xxs-reader-actual-tensors.md)
- [AI-assisted P1.69 work record, 2026-12-04](2026-12-04-ai-work-p1-69.md)
- [P1.70 standalone IQ2_XXS decoder, 2026-12-04](2026-12-04-p1-70-iq2-xxs-decoder.md)
- [AI-assisted P1.70 work record, 2026-12-04](2026-12-04-ai-work-p1-70.md)
- [P1.71 actual IQ2_XXS tensor parity, 2026-12-04](2026-12-04-p1-71-iq2-xxs-actual-tensors.md)
- [AI-assisted P1.71 work record, 2026-12-04](2026-12-04-ai-work-p1-71.md)
- [P1.72 IQ2_XXS generic GGUF reader integration, 2026-12-04](2026-12-04-p1-72-iq2-xxs-reader-integration.md)
- [P1.73 actual IQ2_XXS reader parity, 2026-12-04](2026-12-04-p1-73-iq2-xxs-reader-actual-tensors.md)
- [AI-assisted P1.72–P1.73 work record, 2026-12-04](2026-12-04-ai-work-p1-73.md)
- [P1.74 standalone IQ2_XS decoder, 2026-12-04](2026-12-04-p1-74-iq2-xs-decoder.md)
- [AI-assisted P1.74 work record, 2026-12-04](2026-12-04-ai-work-p1-74.md)
- [P1.75 actual IQ2_XS tensor parity, 2026-12-04](2026-12-04-p1-75-iq2-xs-actual-tensors.md)
- [AI-assisted P1.75 work record, 2026-12-04](2026-12-04-ai-work-p1-75.md)
- [P1.76 IQ2_XS generic GGUF reader integration, 2026-12-04](2026-12-04-p1-76-iq2-xs-reader-integration.md)
- [P1.77 actual IQ2_XS reader parity, 2026-12-04](2026-12-04-p1-77-iq2-xs-reader-actual-tensors.md)
- [AI-assisted P1.76–P1.77 work record, 2026-12-04](2026-12-04-ai-work-p1-77.md)
- [P1.78 standalone IQ1_S decoder, 2026-12-04](2026-12-04-p1-78-iq1-s-decoder.md)
- [AI-assisted P1.78 work record, 2026-12-04](2026-12-04-ai-work-p1-78.md)
- [P1.79 actual IQ1_S tensor parity, 2026-12-04](2026-12-04-p1-79-iq1-s-actual-tensors.md)
- [AI-assisted P1.79 work record, 2026-12-04](2026-12-04-ai-work-p1-79.md)
- [P1.80 IQ1_S generic GGUF reader integration, 2026-12-04](2026-12-04-p1-80-iq1-s-reader-integration.md)
- [P1.81 actual IQ1_S reader parity, 2026-12-04](2026-12-04-p1-81-iq1-s-reader-actual-tensors.md)
- [AI-assisted P1.80–P1.81 work record, 2026-12-04](2026-12-04-ai-work-p1-81.md)
- [P1.82 standalone IQ2_S decoder, 2026-12-04](2026-12-04-p1-82-iq2-s-decoder.md)
- [AI-assisted P1.82 work record, 2026-12-04](2026-12-04-ai-work-p1-82.md)

- [P1.83 actual IQ2_S tensor parity, 2026-12-04](2026-12-04-p1-83-iq2-s-actual-tensors.md)
- [AI-assisted P1.83 work record, 2026-12-04](2026-12-04-ai-work-p1-83.md)

- [P1.84 IQ2_S generic reader integration, 2026-12-04](2026-12-04-p1-84-iq2-s-reader-integration.md)
- [AI-assisted P1.84 work record, 2026-12-04](2026-12-04-ai-work-p1-84.md)

- [P1.85 actual IQ2_S reader parity, 2026-12-04](2026-12-04-p1-85-iq2-s-reader-actual-tensors.md)
- [AI-assisted P1.85 work record, 2026-12-04](2026-12-04-ai-work-p1-85.md)

- [P1.86 standalone IQ4_XS decoder, 2026-12-04](2026-12-04-p1-86-iq4-xs-decoder.md)
- [AI-assisted P1.86 work record, 2026-12-04](2026-12-04-ai-work-p1-86.md)

- [P1.87 actual IQ4_XS tensor parity, 2026-12-04](2026-12-04-p1-87-iq4-xs-actual-tensors.md)
- [AI-assisted P1.87 work record, 2026-12-04](2026-12-04-ai-work-p1-87.md)

- [P1.88 IQ4_XS generic reader integration, 2026-12-04](2026-12-04-p1-88-iq4-xs-reader-integration.md)
- [AI-assisted P1.88 work record, 2026-12-04](2026-12-04-ai-work-p1-88.md)

- [P1.89 actual IQ4_XS reader parity, 2026-12-04](2026-12-04-p1-89-iq4-xs-reader-actual-tensors.md)
- [AI-assisted P1.89 work record, 2026-12-04](2026-12-04-ai-work-p1-89.md)

- [P1.90 per-variant quantization coverage reconciliation, 2026-12-04](2026-12-04-p1-90-quant-coverage.md)
- [AI-assisted P1.90 work record, 2026-12-04](2026-12-04-ai-work-p1-90.md)

- [P1.91 IQ4_XS parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-91-iq4-xs-iq3s-actual-tensors.md)
- [AI-assisted P1.91 work record, 2026-12-04](2026-12-04-ai-work-p1-91.md)

- [P1.92 IQ4_XS reader parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-92-iq4-xs-iq3s-reader-actual-tensors.md)
- [AI-assisted P1.92 work record, 2026-12-04](2026-12-04-ai-work-p1-92.md)

- [P1.93 IQ2_XS parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-93-iq2-xs-iq3s-actual-tensors.md)
- [AI-assisted P1.93 work record, 2026-12-04](2026-12-04-ai-work-p1-93.md)

- [P1.94 IQ2_XS reader parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-94-iq2-xs-iq3s-reader-actual-tensors.md)
- [AI-assisted P1.94 work record, 2026-12-04](2026-12-04-ai-work-p1-94.md)

- [P1.95 IQ1_S parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-95-iq1-s-iq3s-actual-tensors.md)
- [AI-assisted P1.95 work record, 2026-12-04](2026-12-04-ai-work-p1-95.md)

- [P1.96 IQ1_S reader parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-96-iq1-s-iq3s-reader-actual-tensors.md)
- [AI-assisted P1.96 work record, 2026-12-04](2026-12-04-ai-work-p1-96.md)

- [P1.97 IQ2_S parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-97-iq2-s-iq3s-actual-tensors.md)
- [AI-assisted P1.97 work record, 2026-12-04](2026-12-04-ai-work-p1-97.md)

- [P1.98 IQ2_S reader parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-98-iq2-s-iq3s-reader-actual-tensors.md)
- [AI-assisted P1.98 work record, 2026-12-04](2026-12-04-ai-work-p1-98.md)

- [P1.99 IQ3_XXS parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-99-iq3-xxs-iq3s-actual-tensors.md)
- [AI-assisted P1.99 work record, 2026-12-04](2026-12-04-ai-work-p1-99.md)

- [P1.100 IQ3_XXS reader parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-100-iq3-xxs-iq3s-reader-actual-tensors.md)
- [AI-assisted P1.100 work record, 2026-12-04](2026-12-04-ai-work-p1-100.md)

- [P1.101 IQ2_XXS parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-101-iq2-xxs-iq3s-actual-tensors.md)
- [AI-assisted P1.101 work record, 2026-12-04](2026-12-04-ai-work-p1-101.md)

- [P1.102 IQ2_XXS reader parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-102-iq2-xxs-iq3s-reader-actual-tensors.md)
- [AI-assisted P1.102 work record, 2026-12-04](2026-12-04-ai-work-p1-102.md)

- [P1.103 BF16 reader parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-103-bf16-iq3s-reader-actual-tensors.md)
- [AI-assisted P1.103 work record, 2026-12-04](2026-12-04-ai-work-p1-103.md)

- [P1.104 F32 reader parity for the IQ3_S variant, 2026-12-04](2026-12-04-p1-104-f32-iq3s-reader-actual-tensors.md)
- [AI-assisted P1.104 work record, 2026-12-04](2026-12-04-ai-work-p1-104.md)

- [P1.105 IQ3_XXS exact header inventory, 2026-12-04](2026-12-04-p1-105-iq3-xxs-full-header-inventory.md)
- [AI-assisted P1.105 work record, 2026-12-04](2026-12-04-ai-work-p1-105.md)

- [P1.106 Q8_0 parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-106-q8-iq3xxs-actual-tensors.md)
- [AI-assisted P1.106 work record, 2026-12-04](2026-12-04-ai-work-p1-106.md)

- [P1.107 Q4_K parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-107-q4-k-iq3xxs-actual-tensors.md)
- [AI-assisted P1.107 work record, 2026-12-04](2026-12-04-ai-work-p1-107.md)

- [P1.108 Q5_K parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-108-q5-k-iq3xxs-actual-tensors.md)
- [AI-assisted P1.108 work record, 2026-12-04](2026-12-04-ai-work-p1-108.md)

- [P1.109 Q6_K parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-109-q6-k-iq3xxs-actual-tensors.md)
- [AI-assisted P1.109 work record, 2026-12-04](2026-12-04-ai-work-p1-109.md)

- [P1.110 IQ4_NL parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-110-iq4-nl-iq3xxs-actual-tensors.md)
- [AI-assisted P1.110 work record, 2026-12-04](2026-12-04-ai-work-p1-110.md)

- [P1.111 IQ3_S parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-111-iq3-s-iq3xxs-actual-tensors.md)
- [AI-assisted P1.111 work record, 2026-12-04](2026-12-04-ai-work-p1-111.md)

- [P1.112 BF16 reader parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-112-bf16-iq3xxs-reader-actual-tensors.md)
- [AI-assisted P1.112 work record, 2026-12-04](2026-12-04-ai-work-p1-112.md)

- [P1.113 F32 reader parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-113-f32-iq3xxs-reader-actual-tensors.md)
- [AI-assisted P1.113 work record, 2026-12-04](2026-12-04-ai-work-p1-113.md)

- [P1.114 Q4_K reader parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-114-q4-k-iq3xxs-reader-actual-tensors.md)
- [AI-assisted P1.114 work record, 2026-12-04](2026-12-04-ai-work-p1-114.md)

- [P1.115 Q5_K reader parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-115-q5-k-iq3xxs-reader-actual-tensors.md)
- [AI-assisted P1.115 work record, 2026-12-04](2026-12-04-ai-work-p1-115.md)

- [P1.116 Q6_K reader parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-116-q6-k-iq3xxs-reader-actual-tensors.md)
- [AI-assisted P1.116 work record, 2026-12-04](2026-12-04-ai-work-p1-116.md)

- [P1.117 IQ4_NL reader parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-117-iq4-nl-iq3xxs-reader-actual-tensors.md)
- [AI-assisted P1.117 work record, 2026-12-04](2026-12-04-ai-work-p1-117.md)

- [P1.118 IQ3_S reader parity for the IQ3_XXS variant, 2026-12-04](2026-12-04-p1-118-iq3-s-iq3xxs-reader-actual-tensors.md)
- [AI-assisted P1.118 work record, 2026-12-04](2026-12-04-ai-work-p1-118.md)

- [P1.119 Q2_0 architecture-gate assessment, 2026-12-04](2026-12-04-p1-119-q2-0-architecture-gate.md)
- [AI-assisted P1.119 work record, 2026-12-04](2026-12-04-ai-work-p1-119.md)
