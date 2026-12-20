# P2.13m — Quiet-host CPU/Volta baseline (2026-12-20)

**Commit:** `fdf44391` (stable) · **Host:** T5500 (Xeon X5675, 2× Tesla V100-SXM2-16GB) · **Model:** pinned Qwen3-0.6B Q8_0 `.asmbin` (`/data/llm.asm-p0.11-97b2e54/models/qwen3-0.6b-q8_0.asmbin`)

## Method

- Safe CPU: `build/asm-llm-safe`, `taskset -c 0-5`, `CUDA_VISIBLE_DEVICES=` empty, `-t 6 -c 256 -n 8 --temp 0 --seed 42`.
- Volta GPU1: `build/asm-llm-gpu-volta` (built at this commit), `CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d`, `taskset -c 6-11`, `OMP_NUM_THREADS=1`, exclusive `~/LLM/.gpu.lock`, three repeats.
- Prompt: `The capital of France is`.
- Quiet host: `t5500-openai-frontdoor.service`, `t5500-turbo-gpu0.service`, `t5500-turbo-gpu1.service` stopped before measurement; GPU0 idle (0 MiB, 0%) throughout.

## Results

| Route | Prefill tok/s | Decode tok/s | Tokens |
|---|---|---|---|
| Safe CPU (6 threads) | 5.33 (median of 5.34/5.33/5.33) | 4.28 (median of 4.28/4.24/4.30) | `The capital of France is **Paris**` |
| Volta GPU1 (1 thread) | 554.08 (median of 532.39/554.08/554.34) | 486.56 (median of 470.58/486.56/486.64) | identical |

CPU and GPU generated identical output. GPU1 dmon peak: 57 W / 49°C / 44% SM against the unchanged 150 W configured limit; GPU1 returned to 0 MiB / 0% after the run. GPU0 remained idle (0 MiB, 0%) throughout.

## Scope limits

- Quiet-host condition achieved: no background GPU load, no CPU contention from Turbo replicas.
- No logits parity re-run at this commit (token parity only); P2.13i remains the logits-parity reference.
- RTX matrix remains gated by P0.10.
