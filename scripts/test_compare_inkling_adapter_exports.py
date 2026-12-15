import json
import unittest

from compare_inkling_adapter_exports import compare_exports, sha256

MODULES = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "o_proj": "wo_ud"}


def make_export(vllm=False, changed_key=None):
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    identities = []  # type: ignore[var-annotated]
    for layer in range(24):
        for peft_module, vllm_module in MODULES.items():
            for factor in ("A", "B"):
                identity = (layer, peft_module, factor)
                module = vllm_module if vllm else peft_module
                if vllm:
                    name = f"base_model.model.model.llm.layers.{layer}.attn.{module}.lora_{factor}.weight"
                else:
                    name = f"base_model.model.model.language_model.layers.{layer}.self_attn.{module}.linear.lora_{factor}.weight"
                value = (len(identities) % 255) + 1
                if changed_key == identity:
                    value ^= 0xFF
                start = len(payload)
                payload.append(value)
                header[name] = {"dtype": "F32", "shape": [1, 1], "data_offsets": [start, start + 1]}  # type: ignore[dict-item]
                identities.append(identity)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    return len(encoded).to_bytes(8, "little") + encoded + payload


def manifest_for(peft, vllm):
    return {
        "pi_adapter": {
            "source_weight_file": {"bytes": len(peft), "sha256": sha256(peft)},
            "vllm_weight_file": {"bytes": len(vllm), "sha256": sha256(vllm)},
        }
    }


class AdapterExportParityTests(unittest.TestCase):
    def test_compares_every_paired_tensor(self):
        peft, vllm = make_export(), make_export(vllm=True)
        result = compare_exports(peft, vllm, manifest_for(peft, vllm))
        self.assertEqual(result["tensor_pairs_compared"], 192)
        self.assertTrue(result["tensor_metadata_and_payloads_identical"])
        self.assertIn(
            "base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight",
            result["tensor_name_pairs"][
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight"
            ],
        )
        self.assertFalse(result["model_loaded"])

    def test_rejects_wrong_pinned_file_hash(self):
        peft, vllm = make_export(), make_export(vllm=True)
        manifest = manifest_for(peft, vllm)
        manifest["pi_adapter"]["source_weight_file"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256"):
            compare_exports(peft, vllm, manifest)

    def test_rejects_payload_or_identity_mismatch(self):
        peft = make_export()
        vllm = make_export(vllm=True, changed_key=(0, "q_proj", "A"))
        with self.assertRaisesRegex(ValueError, "payload differs"):
            compare_exports(peft, vllm, manifest_for(peft, vllm))
        vllm = make_export(vllm=True)
        manifest = manifest_for(peft, vllm)
        # Remove one name and refresh the pinned file hash; complete pair coverage must still fail.
        import compare_inkling_adapter_exports as module

        header_end = 8 + int.from_bytes(vllm[:8], "little")
        header = json.loads(vllm[8:header_end])
        header.pop(next(k for k in header if k != "__metadata__"))
        body = vllm[header_end:]
        broken_header = json.dumps(header, separators=(",", ":")).encode()
        broken = len(broken_header).to_bytes(8, "little") + broken_header + body
        manifest["pi_adapter"]["vllm_weight_file"] = {
            "bytes": len(broken),
            "sha256": module.sha256(broken),
        }
        with self.assertRaisesRegex(ValueError, "invalid or overlapping"):
            compare_exports(peft, broken, manifest)


if __name__ == "__main__":
    unittest.main()
