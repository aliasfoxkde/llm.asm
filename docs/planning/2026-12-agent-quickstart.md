# Agent quickstart — llm.asm research branch

Repository: https://github.com/aliasfoxkde/llm.asm  
Branch: research/adapter-aligned-speculation-engram

1. Update the branch and verify HEAD/working tree. Preserve all existing changes.
2. Read AGENTS.md, docs/README.md, docs/PRACTICES.md, and the atomic task register.
3. Read the relevant research/architecture document before touching its subsystem.
4. Execute the first unblocked atomic task; do not create another high-level plan.
5. Keep changes small, feature-gated and independently testable. Preserve a serial/correctness reference.
6. Record exact commands, hashes, hardware, tests, benchmark evidence and negative results.
7. Update the task register and roadmap only when acceptance criteria are met.
8. Commit logical changes separately. Never commit weights, private data, secrets or build outputs.

Current research entry points:
- [Unified research program](../research/2026-12-joint-reasoning-throughput-research-program.md)
- [Qwen4 RCO quantization and loop-adapter review](../research/2026-12-qwen4-rco-quantization-and-loop-adapter-review.md)
- [Qwen4 CodeSec-REAP expert pruning review](../research/2026-12-qwen4-codesec-reap-review.md)
- [Platform roadmap](2026-12-platform-architecture-roadmap.md)
- [Atomic task register](2026-12-atomic-task-register.md)
- [Detailed handoff and constraints](2026-12-agent-handoff.md)

**Next action:** verify branch state, then execute the first unblocked task from the existing register. Do not ask for confirmation unless a real external decision or access permission blocks execution.
