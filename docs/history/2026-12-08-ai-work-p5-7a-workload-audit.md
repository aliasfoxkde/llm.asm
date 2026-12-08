# AI work record — P5.7a workload evidence audit

- **Task:** audit benchmark evidence before defining interactive coding, batch, long-context, reasoning/research and general-chat profiles.
- **Skills/instructions:** task-execution, benchmarking and docs-maintenance guidance applied; P0/P4 checklists and benchmark protocol consulted.
- **Finding:** P4.4 offers one repeated, short Qwen3 fixed probe; P0.19g has a single upstream Qwen4+Pi-Agent function-call request; P0.19f.4 has repeated upstream Qwen4 512/128 GPU1 measurements; P0.19b has task-quality pilot rows but not matched performance. There are no runtime-config batch/concurrency or long-context sweeps.
- **Decision:** record P5.7a complete and keep parent P5.7 open. Do not relabel fixed probes or upstream results as supported llm.asm workload profiles.
- **Validation:** references checked against the source reports and task checklists; documentation links checked with make docs-check.
- **Limitations:** no new performance run or profile selection occurred. P5.7b requires workload-matched benchmark captures on supported runtime/model routes.
