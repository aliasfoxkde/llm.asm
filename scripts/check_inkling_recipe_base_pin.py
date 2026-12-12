#!/usr/bin/env python3
"""Check whether the pinned released adapter recipe names a base revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


EXPECTED = {
    "recipe_yaml": "30f0960541bcff488c7d88222d2361af44f4e612fb2f88372cfde7571a6cc4e1",
    "train_script": "0fdbe28775203c69abf545bef5129c74e775568b13e6f9bd7ebc5a1b02a77d3b",
}
BASE_ID = "thinkingmachines/Inkling-2-Mini"


def check_recipe(recipe_raw: bytes, train_raw: bytes, adapter_config: dict) -> dict:
    hashes = {
        "recipe_yaml": hashlib.sha256(recipe_raw).hexdigest(),
        "train_script": hashlib.sha256(train_raw).hexdigest(),
    }
    if hashes != EXPECTED:
        raise ValueError("pinned public recipe bytes changed; refresh this evidence review")
    recipe = recipe_raw.decode()
    train = train_raw.decode()
    model_ids = re.findall(r"^\s*model_id:\s*([^\s#]+)", recipe, flags=re.MULTILINE)
    command_models = re.findall(r"--model\s+([^\s\\]+)", train)
    if model_ids != [BASE_ID] or BASE_ID not in command_models:
        raise ValueError("released recipe does not identify the expected base model")
    if re.search(
        r"(?:^|\s)--revision(?:\s|=)|^\s*revision:\s*\S+", recipe + "\n" + train, flags=re.MULTILINE
    ):
        raise ValueError("released recipe now includes a model revision pin")
    if (
        adapter_config.get("base_model_name_or_path") != BASE_ID
        or adapter_config.get("revision") is not None
    ):
        raise ValueError("adapter PEFT config no longer matches the unpinned recipe finding")
    return {
        "schema": "llm.asm.inkling-adapter-recipe-base-pin-check",
        "schema_version": 1,
        "training_recipe_files_sha256": hashes,
        "recipe_model_ids": model_ids,
        "training_command_model_ids": command_models,
        "base_model_revision_explicitly_pinned": False,
        "peft_adapter_revision_field": adapter_config.get("revision"),
        "adapter_training_job_exact_revision_resolved": False,
        "runtime_executable": False,
        "limitation": "Released recipe and adapter config identify the model repository but not the commit resolved by the original training job.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe-yaml", type=Path, required=True)
    parser.add_argument("--train-script", type=Path, required=True)
    parser.add_argument("--adapter-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = check_recipe(
        args.recipe_yaml.read_bytes(),
        args.train_script.read_bytes(),
        json.loads(args.adapter_config.read_text()),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: pinned recipe identifies base repository but does not pin a commit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
