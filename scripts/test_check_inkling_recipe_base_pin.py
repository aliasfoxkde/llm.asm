import json
import unittest
from pathlib import Path
from typing import Any

from check_inkling_recipe_base_pin import check_recipe

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


class AdapterRecipeBasePinTests(unittest.TestCase):
    config: Any
    recipe: Any
    train: Any

    @classmethod
    def setUpClass(cls):
        cls.recipe = (EVIDENCE / "2026-12-05-p1-137-recipe.yaml").read_bytes()
        cls.train = (EVIDENCE / "2026-12-05-p1-137-train_hf_jobs.sh").read_bytes()
        cls.config = json.loads(
            (EVIDENCE / "2026-12-05-p1-134-upstream-adapter-config.json").read_text()
        )

    def test_pinned_recipe_identifies_model_but_not_revision(self):
        result = check_recipe(self.recipe, self.train, self.config)
        self.assertFalse(result["base_model_revision_explicitly_pinned"])
        self.assertEqual(result["recipe_model_ids"], ["thinkingmachines/Inkling-2-Mini"])
        self.assertEqual(result["peft_adapter_revision_field"], None)

    def test_rejects_unreviewed_recipe_or_config_drift(self):
        with self.assertRaisesRegex(ValueError, "bytes changed"):
            check_recipe(self.recipe + b"\n", self.train, self.config)
        config = dict(self.config, revision="a" * 40)
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            check_recipe(self.recipe, self.train, config)


if __name__ == "__main__":
    unittest.main()
