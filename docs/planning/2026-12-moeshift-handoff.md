# Agent handoff: MoEShift SSD expert offload research

**Branch:** research/moeshift-ssd-expert-offload-2026-12  
**Scope:** documentation and feasibility work only. No runtime implementation is authorized by this handoff.

## Read first

1. Read AGENTS.md if present, then docs/PRACTICES.md and docs/ROADMAP.md.
2. Read docs/research/2026-12-moeshift-ssd-expert-offload.md.
3. Read the MoEShift source map in that audit before proposing code.

## Objective

Determine whether storage-tiered MoE expert residency is a viable optional extension for llm.asm. Do not port MoEShift code or Metal-specific assumptions. Preserve the current compact x86/NVIDIA architecture and its accuracy gates.

## First task: R16.0 feasibility gate

Produce a short implementation decision record that answers:

- Which MoE model architecture and exact quantized checkpoint can llm.asm execute today? Identify the real router output and expert tensor format. If none is fully supported, say so and stop before storage paging implementation.
- What are model bytes per expert/layer, active experts per token, resident weight bytes, KV/state bytes and expected memory deficit?
- What target device/backend is being tested? Measure host RAM, VRAM, SSD sustained/random read, PCIe transfer and free-memory headroom.
- Can an all-resident baseline execute the same model with reference-quality output?
- Is SSD paging a performance target or a capacity-only target on that hardware?

Deliver the measurements, source links, known unknowns and a go/no-go recommendation in docs/research. Keep any model weights and generated expert files out of Git.

## If and only if R16.0 passes

Proceed atomically through R16.1–R16.8 in docs/tasks/2026-12-moeshift-integration.md:

1. Instrument actual router-selected expert IDs and per-layer trace statistics.
2. Define a versioned expert manifest and offline packer. Preserve original quant bytes and verify every extracted byte against the source.
3. Prototype bounded host/SSD expert storage with explicit slot ownership, pending-read state, cancellation and failure handling.
4. Separate prefill capacity from decode working-set capacity.
5. Compare LRU, LFU and demand-LRFU using captured traces. Keep predictions advisory only.
6. Add backend-specific asynchronous staging and resident/missing compute overlap. CUDA host-to-device copies require explicit pinned staging and event dependencies.
7. Add deterministic tests for mapping, eviction, concurrent readers, partial reads, cancellation, model mismatch and phase transitions.
8. Benchmark resident vs offloaded paths with cold/warm SSD, concurrency, memory, I/O, power and tokens/joule.

## Hard constraints

- The actual model router remains authoritative; a predictor only schedules data movement.
- Never publish a partially read expert slot.
- No global blocking wait for speculative/prefetch batches. Missing predictions must use normal demand loading.
- Keep SSD offload optional and outside the bare-metal kernel image.
- Do not make a performance claim from cache-hit rate alone.
- Do not weaken accuracy gates to compensate for I/O or transfer costs.
- No model weights, binaries, machine-specific configs or private benchmark prompts in Git.
- Do not alter unrelated roadmap priorities R1, R2 or R10.
- Run the existing regression/accuracy suite for any implementation branch; add focused tests before wiring in backend code.

**Expected first commit:** feasibility record only. Continue to the prototype only with a measured go decision.
