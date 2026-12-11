# U4 — Algorithmic systems research and transfer assessment

**Purpose:** investigate the algorithms and systems logic of selected inference/edge runtimes, then determine what is worth independently implementing in NASM/PTX. This is a documentation and prototype-planning phase; it does not authorize production runtime changes.

- [ ] **U4.0 — Create the source-pinned reference ledger.** Pin Basalt, vLLM, llama.cpp, tinygrad, LiteRT and LiteRT-LM by exact commit. Record repository license, relevant files and capture date. **Acceptance:** source-lock.json and each report are consistent; no branch name is used as a revision identifier.
- [ ] **U4.1 — Deep-dive Basalt.** Document Inkling execution semantics, mixed precision pack, KV formats, CPU/GPU expert overlap, expert promotion/demotion, prompt loans, multi-GPU peer/split, slot admission and speculative methods. **Acceptance:** include state-machine diagrams, owners, state lifetimes, transfer/sync boundaries, failure paths and hardware assumptions. Cross-check model semantics against pinned upstream/source rather than using Basalt as the sole oracle.
- [ ] **U4.2 — Deep-dive vLLM.** Document paged KV, request admission, continuous batching, chunked prefill, prefix caching, offload manager/worker boundaries, asynchronous transfer lifecycle and EPLB windows. **Acceptance:** separate framework-specific details from transferable ownership and scheduling algorithms.
- [ ] **U4.3 — Deep-dive llama.cpp.** Document GGUF and quant metadata semantics, dequant/row-layout reference points, MoE CPU-share and direct-I/O staging, cache policy and speculative-family distinctions. **Acceptance:** map exact code/docs and define where it can be a portable oracle for the fork.
- [ ] **U4.4 — Deep-dive tinygrad.** Document tensor IR, lowering, JIT graph execution, kernel scheduling/BEAM search, custom-kernel eligibility/fallback and DSpark verification. **Acceptance:** identify which experiments can be done offline before PTX implementation.
- [ ] **U4.5 — Deep-dive LiteRT/LiteRT-LM.** Document compiler-plugin/dispatch boundary, stable C ABI, callback tables, delegate fallback, model metadata and Android packaging. **Acceptance:** distinguish generic LiteRT NPU support from actual LiteRT-LM support and exact Snapdragon 6 Gen 3/QNN operator coverage.
- [ ] **U4.6 — Produce cross-project transfer matrix.** At minimum compare KV cache/allocator, MoE residency, expert prefetch, CPU/GPU work overlap, batching/scheduler, speculative decoding, quantized GEMM, kernel search and mobile dispatch. **Acceptance:** each row includes algorithm, source pin, invariants, target hardware, active phase owner, complexity, validation oracle and disposition.
- [ ] **U4.7 — Select no more than three future prototype candidates.** Rank by likely benefit, hardware availability, complexity, correctness risk and active-task overlap. **Acceptance:** proposals are explicitly non-blocking; do not create another runtime backlog for low-value ideas.
- [ ] **U4.8 — Record independent prototype contracts.** For each selected candidate, specify math, inputs/outputs, state mutation, numerical tolerances, deterministic behavior, resource ownership and fallback. **Acceptance:** candidate can be tested with a CPU/NumPy oracle without modifying production runtime.
- [ ] **U4.9 — Integrate conclusions into U3 ADR.** Update keep/adapt/prototype/defer/reject decisions and the long-term architecture roadmap. **Acceptance:** each accepted idea has an owner, prerequisites, proof plan and conflict check.

## Required transfer assessment

For every idea, answer:
1. What problem does the source system solve?
2. What is the algorithm, including equations, data structures and transition semantics?
3. What invariants make it correct?
4. Which assumptions depend on its framework, runtime, ISA or hardware?
5. Can the idea be reimplemented independently in NASM/PTX?
6. Does an existing phase already own it?
7. What oracle can validate it?
8. What workload and hardware would demonstrate value?
9. What is the keep/adapt/prototype/defer/reject recommendation?

## Hard constraints

- No copied source or generated kernel code.
- No implementation in production runtime, shared operators or active task-owned files.
- No GPU or T5500 benchmark/test workload.
- No assumption that a concept that works on Blackwell maps to V100.
- No claim of mobile NPU support without exact SoC, driver and operator coverage evidence.
- Do not conflate DFlash2, DSpark, MTP, EAGLE or n-gram/suffix speculation.
