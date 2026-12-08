# AI work record — P5.10 runtime configuration guide

- **Activity:** resumed P5 task execution in the designated worktree and branch; reviewed the runtime CLI, allowlisted Expert paths, schema, support matrix, task checklist and repository documentation map.
- **Skills:** applied repository `docs-maintenance` guidance. Previously in this work session, `task-execution`, `benchmarking` and `hardware-inventory` were applied for the related roadmap work.
- **Implementation:** added a user-guide index and runtime configuration guide; linked the guide from the root README, docs map and feature matrix; updated P5 task status and history.
- **Evidence:** configuration support is limited to the documented Qwen3 CPU and experimental UUID-pinned V100 paths. Qwen4/Inkling are not represented as supported `llm.asm` runtimes. Automatic suggestions, Expert candidates and imported bundles are not silently applied; runner execution is explicit.
- **Validation:** checked documented Expert dotted paths against the CLI allowlist and schema; `make docs-check` and `git diff --check` pass. No inference benchmark was run for this documentation task.
- **GPU0 question:** Inkling has not been run on GPU0, so there are no Inkling GPU0 benchmark numbers or utilization statistics. Historical upstream `llama.cpp` Inkling results are GPU1 only and are not `llm.asm` runtime measurements.
