# P2.13l — Current-HEAD supported CPU/Volta refresh (2026-12-20)

**Commit:** `59ecc6fa` (stable) · **Host:** T5500 (Xeon X5675, 2× Tesla V100-SXM2-16GB) · **Model:** pinned Qwen3-0.6B Q8_0 `.asmbin` (`/data/llm.asm-p0.11-97b2e54/models/qwen3-0.6b-q8_0.asmbin`)

## Method

- Safe CPU: `build/asm-llm-safe`, `taskset -c 0-5`, `CUDA_VISIBLE_DEVICES=` empty, `-t 6 -c 256 -n 8 --temp 0 --seed 42`.
- Volta GPU1: `build/asm-llm-gpu-volta` (built at this commit), `CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d`, `taskset -c 6-11`, `OMP_NUM_THREADS=1`, exclusive `~/LLM/.gpu.lock`, three repeats.
- Prompt: `The capital of France is`.

## Results

| Route | Prefill tok/s | Decode tok/s | Tokens |
|---|---|---|---|
| Safe CPU (6 threads) | 4.20 (median of 3.99/4.00/4.22) | 3.27 (median of 2.94/3.27/3.27) | `785,6722,315,9625,374,3070,59604,334` |
| Volta GPU1 (1 thread) | 562.81 (median of 520.26/562.81/563.84) | 486.57 (median of 469.76/486.57/486.91) | identical |

CPU and GPU generated the identical eight token IDs. GPU1 dmon peak: 59 W / 49°C / 26% SM against the unchanged 150 W configured limit; GPU1 returned to 0 MiB / 0%. GPU0 remained occupied by the user's active Turbo service (92–99% utilization, 14,899 MiB) and was not touched.

## Scope limits

- GPU0 background load means this is **not** a quiet-host result; P2.13 remains partial.
- No logits parity re-run at this commit (token parity only); P2.13i remains the logits-parity reference.
- RTX matrix remains gated by P0.10.
