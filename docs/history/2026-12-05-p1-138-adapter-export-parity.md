# P1.138 PEFT and vLLM adapter export parity

- **Date:** 2026-12-05
- **Scope:** verify the two official adapter exports at pinned revision `4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c`. Downloaded only the 53 MB adapter files into an automatically removed temporary directory; no base model weights were downloaded, loaded or executed.
- **File identity:** PEFT export is 53,507,400 bytes with SHA256 `fbe6a110c14435d6ccaede0f9d3e0ecb8040f5c16029a6d5e38bbd77858b0b12`; vLLM export is 53,504,520 bytes with SHA256 `5bc115a58d2129fa91fa7a89856191cd0dabc1066ef07ebfedf8f496a392b4d1`.
- **Result:** hashes match the manifest. All 192 PEFT/vLLM tensor pairs match dtype, shape, and exact payload bytes. Directly verified name mapping across all 24 layers:

  | PEFT target | vLLM family | Tensor pairs |
  |---|---|---:|
  | `q_proj` | `wq_du` | 48 |
  | `k_proj` | `wk_dv` | 48 |
  | `v_proj` | `wv_dv` | 48 |
  | `o_proj` | `wo_ud` | 48 |

- **Validation:** synthetic comparator tests — 3 passed; full pinned artifact comparison — 192/192 exact payload matches; Python compilation and `git diff --check` passed.
- **Evidence:** [machine-readable per-pair parity](evidence/2026-12-05-p1-138-adapter-export-parity.json), [pinned PEFT export](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/blob/4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c/adapter_model.safetensors), [pinned vLLM export](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/blob/4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c/vllm/adapter_model.safetensors), [pinned PEFT config](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/blob/4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c/adapter_config.json), [comparator](../../scripts/compare_inkling_adapter_exports.py), [tests](../../scripts/test_compare_inkling_adapter_exports.py).
- **Correction (2026-12-05):** the initial report commit transcribed the vLLM SHA256 incorrectly; the value above now matches the manifest and machine evidence. The comparison itself checked the correct manifest SHA before tensor parity.
- **Limits:** adapter file parity does not add adapter or Inkling model execution to `llm.asm`. Exact base commit used by training remains unpinned; model inference and task-quality validation remain unavailable here.
- **Next:** P1.139 — review the remaining Inkling runtime prerequisites and identify the first executable model milestone that can be validated on an available safe CPU target; keep GPU gates closed.
