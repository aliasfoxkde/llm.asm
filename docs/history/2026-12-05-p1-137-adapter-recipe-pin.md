# P1.137 Adapter training recipe revision audit

- **Date:** 2026-12-05
- **Scope:** inspect the public released TRL recipe linked from the adapter model card at immutable recipe commit `51eba78146938c1a4154845f05de147468454e28`.
- **Finding:** `recipe.yaml` sets `model_id: thinkingmachines/Inkling-2-Mini`; `train_hf_jobs.sh` passes `--model thinkingmachines/Inkling-2-Mini`. Neither file supplies a base-model revision. The pinned PEFT `adapter_config.json` also has `revision: null`.
- **Conclusion:** public recipe/config evidence does not resolve which base commit the original training job loaded. P1.136 shows the checkpoint weight object was stable across public revisions around publication, but does not prove the training job's resolved commit or exclude private/local state.
- **Validation:** `python3 scripts/test_check_inkling_recipe_base_pin.py` — 2 passed; pinned-file checker passed; compilation and whitespace checks passed.
- **Evidence:** [machine check](evidence/2026-12-05-p1-137-recipe-base-pin-check.json), [pinned recipe YAML](evidence/2026-12-05-p1-137-recipe.yaml), [training script](evidence/2026-12-05-p1-137-train_hf_jobs.sh), [pinned recipe README](evidence/2026-12-05-p1-137-README.txt), [upstream recipe folder at commit](https://huggingface.co/spaces/trl-lib/trl-recipes/tree/51eba78146938c1a4154845f05de147468454e28/recipes/harness-adapters/Inkling-2-Mini), [checker](../../scripts/check_inkling_recipe_base_pin.py), [tests](../../scripts/test_check_inkling_recipe_base_pin.py).
- **Next:** P1.138 — trace root PEFT target names to transformed vLLM family names through pinned training/conversion source.
