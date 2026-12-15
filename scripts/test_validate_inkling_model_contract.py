import copy
import json
import unittest
from pathlib import Path
from typing import Any

from validate_inkling_model_contract import build_contract

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name):
    return json.loads((EVIDENCE / name).read_text())


class ContractTests(unittest.TestCase):
    adapter_parity: dict[str, Any]
    adapter_validation: dict[str, Any]
    input_contract: dict[str, Any]
    inventory: dict[str, Any]
    inventory_raw: Any
    manifest: dict[str, Any]
    preflight: dict[str, Any]
    sidecar: dict[str, Any]
    sidecar_validation: dict[str, Any]

    def setUp(self):
        self.manifest = load("2026-12-04-inkling-model-manifest.json")
        self.inventory = load("2026-12-05-p1-122-inkling-tensor-role-map.json")
        self.inventory_raw = json.dumps(self.inventory, sort_keys=True).encode()
        inv_hash = self.inventory["source_inventory_sha256"]
        self.sidecar = {
            "format": "llm.asm.inkling-sidecar",
            "version": 1,
            "source": {"inventory_sha256": inv_hash},
            "tensors": [{}] * 704,
            "execution": {
                "executable": False,
                "payload_transformed": False,
                "runtime_family_status": "unsupported",
            },
        }
        import hashlib

        self.sidecar_validation = {
            "schema": "llm.asm.inkling-sidecar-validation",
            "source_inventory_sha256": inv_hash,
            "tensor_count": 704,
            "source_identity_match": True,
            "all_tensor_records_match": True,
            "ranges_valid_and_non_overlapping": True,
            "runtime_executable": False,
            "payload_transformed": False,
            "sidecar_sha256": hashlib.sha256(
                json.dumps(self.sidecar, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }
        self.input_contract = load("2026-12-05-p1-128-inkling-model-input-contract.json")
        self.preflight = load("2026-12-05-p1-131-converter-input-preflight.json")
        self.preflight["source_inventory_sha256"] = inv_hash
        self.adapter_validation = load("2026-12-05-p1-134-adapter-validation.json")
        self.adapter_parity = load("2026-12-05-p1-138-adapter-export-parity.json")

    def call(self):
        return build_contract(
            self.manifest,
            self.inventory,
            self.inventory_raw,
            self.sidecar,
            self.sidecar_validation,
            self.input_contract,
            self.preflight,
            self.adapter_validation,
            self.adapter_parity,
        )

    def test_valid_contract_is_metadata_only_and_non_executable(self):
        result = self.call()
        self.assertEqual(result["tensor_count"], 704)
        self.assertEqual(result["adapter_tensor_pairs_payload_equal"], 192)
        self.assertIs(result["contract_validated"], True)
        self.assertIs(result["runtime_executable"], False)
        self.assertIs(result["conversion_allowed"], False)
        self.assertIs(result["inference_performed"], False)
        self.assertIs(result["adapter_training_base_revision_pinned"], False)

    def test_wrong_base_revision_rejected(self):
        bad = copy.deepcopy(self.manifest)
        bad["base_model"]["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned Inkling"):
            build_contract(
                bad,
                self.inventory,
                self.inventory_raw,
                self.sidecar,
                self.sidecar_validation,
                self.input_contract,
                self.preflight,
                self.adapter_validation,
                self.adapter_parity,
            )

    def test_inventory_crosswalk_mismatch_rejected(self):
        bad = copy.deepcopy(self.sidecar_validation)
        bad["source_inventory_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sidecar validation"):
            build_contract(
                self.manifest,
                self.inventory,
                self.inventory_raw,
                self.sidecar,
                bad,
                self.input_contract,
                self.preflight,
                self.adapter_validation,
                self.adapter_parity,
            )

    def test_runtime_enabled_sidecar_rejected(self):
        bad = copy.deepcopy(self.sidecar)
        bad["execution"]["executable"] = True
        with self.assertRaisesRegex(ValueError, "serialized sidecar"):
            build_contract(
                self.manifest,
                self.inventory,
                self.inventory_raw,
                bad,
                self.sidecar_validation,
                self.input_contract,
                self.preflight,
                self.adapter_validation,
                self.adapter_parity,
            )

    def test_changed_tokenizer_pin_rejected(self):
        bad = copy.deepcopy(self.input_contract)
        bad["source_gguf_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "input contract"):
            build_contract(
                self.manifest,
                self.inventory,
                self.inventory_raw,
                self.sidecar,
                self.sidecar_validation,
                bad,
                self.preflight,
                self.adapter_validation,
                self.adapter_parity,
            )

    def test_adapter_pair_count_or_execution_claim_rejected(self):
        bad = copy.deepcopy(self.adapter_parity)
        bad["tensor_pairs_compared"] = 191
        with self.assertRaisesRegex(ValueError, "adapter export parity"):
            build_contract(
                self.manifest,
                self.inventory,
                self.inventory_raw,
                self.sidecar,
                self.sidecar_validation,
                self.input_contract,
                self.preflight,
                self.adapter_validation,
                bad,
            )
        bad = copy.deepcopy(self.adapter_parity)
        bad["adapter_applied"] = True
        with self.assertRaisesRegex(ValueError, "adapter export parity"):
            build_contract(
                self.manifest,
                self.inventory,
                self.inventory_raw,
                self.sidecar,
                self.sidecar_validation,
                self.input_contract,
                self.preflight,
                self.adapter_validation,
                bad,
            )


if __name__ == "__main__":
    unittest.main()
