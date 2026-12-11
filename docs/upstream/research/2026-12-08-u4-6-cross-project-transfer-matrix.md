# U4.6 — Cross-project transfer matrix

**Task:** U4.6 — Produce cross-project transfer matrix  
**Date:** 2026-12-08  
**Evidence class:** source-inspected from U4.1-U4.5 deep-dives

## Executive summary

This matrix compares algorithmic patterns across Basalt, vLLM, llama.cpp, tinygrad and LiteRT/LiteRT-LM. It identifies transferable principles, active-phase owners, complexity, validation oracles and disposition recommendations.

## Transfer matrix

| Concept | Source projects | Algorithm | Source pin | Invariants | Target hardware | Active phase owner | Complexity | Validation oracle | Disposition |
|---|---|---|---|---|---|---|---|---|---|
| **Paged KV / block allocator** | vLLM, Basalt | Logical positions map to bounded physical blocks with explicit leases | vLLM bcf33c0f, Basalt 50ec8022 | No use-after-free, no prefix aliasing, no stale block table | RTX 5060 Ti, V100 | Future serving work; do not collide with active P3 | Medium | llama.cpp reference, NumPy oracle | **Adapt** — extract lease-tracking pattern |
| **Expert cache + CPU share** | Basalt, llama.cpp | Separate expert placement, route decisions, transfer and compute completion | Basalt 50ec8022, llama.cpp 218c576c | No CPU/GPU result mixed across wrong visit, no stale lease, no route-order drift | RTX 5060 Ti, V100 | P3.8/P3.10/P3.13 owns implementation | High | llama.cpp reference, NumPy oracle | **Adapt** — extract design reference, no parallel implementation |
| **Direct-I/O staging** | llama.cpp | Bounded pinned ring; overlap read, upload and compute | llama.cpp 218c576c | No unbounded pinning, no cache pollution, no hidden I/O wait, no wrong buffer lifetime | Xeon X5675, V100 | P3.13 owns implementation | Medium | llama.cpp reference, hardware counters | **Adapt** — derive fork values from measured hardware |
| **Adaptive placement** | Basalt | Profile prior plus decayed live counters, bounded promotion and hysteresis | Basalt 50ec8022 | No copy thrash, no nondeterministic route scheduling, no capacity reserve | RTX 5060 Ti, V100 | P3 owns policy | Medium | llama.cpp reference, hardware counters | **Adapt** — extract policy principles |
| **DFlash/DSpark speculative** | llama.cpp, tinygrad | Explicit draft family, model metadata, target-state injection, acceptance/rollback contract | llama.cpp 218c576c, tinygrad 3357fd62 | No confused algorithm IDs, no incorrect probability or state mutation | RTX 5060 Ti, V100 | PR #1/#2 and speculative roadmap own research/implementation | High | llama.cpp reference, NumPy oracle | **Adapt** — extract mathematical acceptance rules |
| **Kernel search** | tinygrad | Prototype candidate schedules then validate against a reference and hardware resource model | tinygrad 3357fd62 | No promote local microbenchmark winner that fails integrated workload | RTX 5060 Ti, V100 | Separate future kernel-tuning phase | High | tinygrad oracle, llama.cpp reference | **Prototype** — use as prototyping oracle |
| **NPU delegation** | LiteRT/LiteRT-LM | Compile supported partitions, explicit C ABI dispatch, fallback for unsupported ops | LiteRT c66332f4, LiteRT-LM a06adfc2 | No assuming delegate coverage from SoC brand or one successful op | Snapdragon 6 Gen 3 | P6 mobile feasibility track | High | LiteRT-LM reference, hardware counters | **Defer** — extract pattern, do not add dependency |
| **Quantized artifact schema** | llama.cpp, upstream | Per-tensor type/scale/rounding and consumer role metadata | llama.cpp 218c576c, upstream 4329d9dd | No parser success mistaken for model execution support | All | Existing model format / runtime work | Medium | llama.cpp reference, GGUF parser | **Adapt** — use as portable oracle |
| **Owns/must-not-know boundaries** | vLLM | Explicit role boundaries per component | vLLM bcf33c0f | No component knows forbidden state | All | P3.8/P3.10/P3.13 | Low | Design review | **Adapt** — extract as design checklist |
| **Scheduler/worker/manager separation** | vLLM | Scheduler decides, worker transfers, manager tracks state | vLLM bcf33c0f | No blocking I/O on scheduler thread, no hidden state sharing | All | P3.8/P3.10/P3.13 | Medium | Design review, hardware counters | **Adapt** — extract separation pattern |
| **Staged kernel specialization** | tinygrad | Custom kernels for eligible devices, fallback to general path | tinygrad 3357fd62 | No silent changes to numerical behavior | RTX 5060 Ti, V100 | P1, P2, P3 | Medium | llama.cpp reference, NumPy oracle | **Adapt** — extract eligibility criteria |
| **Fail-closed NPU metadata** | LiteRT-LM | NPU paths disabled unless enabled by bundle metadata or runtime flags | LiteRT-LM a06adfc2 | No assuming NPU support for every model/device | Snapdragon 6 Gen 3 | P6 mobile feasibility track | Low | Hardware counters | **Adapt** — extract fail-closed approach |

## Disposition summary

| Disposition | Count | Concepts |
|---|---|---|
| **Adapt** | 9 | Paged KV, expert cache, direct-I/O, adaptive placement, DFlash/DSpark, quantized artifact schema, owns/must-not-know, scheduler/worker/manager, staged specialization, fail-closed NPU |
| **Prototype** | 1 | Kernel search |
| **Defer** | 1 | NPU delegation |
| **Reject** | 0 | None |

## Critical distinctions

1. **No wholesale upstream merge:** Upstream SASS engine is not justified without measured advantage
2. **No parallel implementation:** Active phases own implementation; this research informs design
3. **No silent degradation:** Fallback paths must be tested and explicit
4. **No hardware assumption:** Same CC does not prove same SKU/driver/performance
5. **No framework dependency:** Extract algorithmic principles, do not import frameworks

## Next steps

1. Select no more than three prototype candidates (U4.7)
2. Record independent prototype contracts (U4.8)
3. Integrate conclusions into U3 ADR (U4.9)

### Evidence class

All claims in this document are **source-inspected** from U4.1-U4.5 deep-dives. No independent reproduction or runtime observation was performed.
