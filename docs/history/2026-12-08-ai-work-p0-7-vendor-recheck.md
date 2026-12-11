# AI work record — P0.7 vendor-source recheck

- **Date:** 2026-12-08.
- **Task:** Recheck the T5500/V100 physical-safety evidence against first-party specifications without running hardware tests or changing the system.
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Skills:** repository `research` and `docs-maintenance`; the research skill requested delegated primary-source review. A worker checked Dell/NVIDIA documents and drafted the research note; the primary links were opened in this session and cross-checked against the task's existing evidence.
- **Sources reviewed:** Dell T5500/T7500 Technical Guide, Dell T5500 specification sheet, NVIDIA Tesla V100 datasheet, and NVIDIA `nvidia-smi` power-reading documentation.
- **Finding:** Dell's 150 W graphics-slot specification applies to the documented T5500 PCIe platform, while NVIDIA lists the V100 PCIe card at 250 W and the SXM2 module at 300 W with passive cooling. The host's `nvidia-smi` identity is SXM2, but the carrier, actual PSU, auxiliary wiring and airflow remain unverified. The 188 W `dmon` sample remains unexplained and above the configured 150 W value.
- **Outcome:** Updated the P0.7 checklist and existing safety note with the source-backed distinction. No safety gate was waived; P0.7 remains open. No hardware commands or GPU workload were run for this research.
- **Record:** [vendor-source recheck](../research/2026-12-08-t5500-v100-p0-7-vendor-source-recheck.md).
