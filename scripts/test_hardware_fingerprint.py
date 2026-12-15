#!/usr/bin/env python3
"""Validate P4.1 hardware fingerprint schemas and stable cache-key behavior."""

from __future__ import annotations

import copy
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"
SCHEMA_PATH = ROOT / "docs/formats/hardware-fingerprint-v1.schema.json"


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def calculate_fingerprints(document: dict) -> dict[str, str]:
    hardware_digest = hashlib.sha256(canonical_json(document["hardware"])).hexdigest()
    environment = {
        "hardware_sha256": hardware_digest,
        "system_software": {
            "os": document["system"]["os"],
            "kernel": document["system"]["kernel"],
        },
        "execution_environment": document["execution_environment"],
    }
    return {
        "hardware_sha256": hardware_digest,
        "environment_sha256": hashlib.sha256(canonical_json(environment)).hexdigest(),
    }


def load_example(host: str) -> dict:
    return json.loads((EVIDENCE / f"2026-12-08-p4-1-hardware-fingerprint-{host}.json").read_text())  # type: ignore[no-any-return]


class HardwareFingerprintTests(unittest.TestCase):
    def test_golden_examples_validate_against_schema(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        schema = json.loads(SCHEMA_PATH.read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(
            schema, format_checker=jsonschema.FormatChecker()
        )
        for host in ("fedora", "t5500"):
            with self.subTest(host=host):
                validator.validate(load_example(host))

    def test_golden_digests_match_canonical_projection(self) -> None:
        for host in ("fedora", "t5500"):
            with self.subTest(host=host):
                document = load_example(host)
                self.assertEqual(document["fingerprints"], calculate_fingerprints(document))

    def test_current_source_t5500_snapshot_matches_schema_and_digests(self) -> None:
        document = json.loads(
            (
                EVIDENCE
                / "2026-12-08-p2-13h-t5500-current-source/hardware-fingerprint-current-source.json"
            ).read_text()
        )
        self.assertEqual(document["fingerprints"], calculate_fingerprints(document))
        self.assertEqual(
            document["fingerprints"]["hardware_sha256"],
            load_example("t5500")["fingerprints"]["hardware_sha256"],
        )
        try:
            import jsonschema
        except ImportError:
            return
        schema = json.loads(SCHEMA_PATH.read_text())
        jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(
            document
        )

    def test_runtime_observations_and_host_alias_do_not_change_fingerprints(self) -> None:
        document = load_example("t5500")
        changed = copy.deepcopy(document)
        changed["generated_at_utc"] = "2030-01-01T00:00:00Z"
        changed["system"]["host_alias"] = "renamed-host"
        changed["runtime_observations"][0]["gpus"][0]["utilization_percent"] = 99
        self.assertEqual(calculate_fingerprints(document), calculate_fingerprints(changed))

    def test_kernel_and_peer_access_change_environment_id_only(self) -> None:
        document = load_example("t5500")
        for mutate in (
            lambda item: item["system"].__setitem__("kernel", "6.8.0-test"),
            lambda item: item["execution_environment"]["gpu_peer_access"][0].__setitem__(
                "can_access_peer", False
            ),
        ):
            changed = copy.deepcopy(document)
            mutate(changed)
            baseline = calculate_fingerprints(document)
            updated = calculate_fingerprints(changed)
            self.assertEqual(baseline["hardware_sha256"], updated["hardware_sha256"])
            self.assertNotEqual(baseline["environment_sha256"], updated["environment_sha256"])

    def test_hardware_change_invalidates_both_digests(self) -> None:
        document = load_example("fedora")
        changed = copy.deepcopy(document)
        changed["hardware"]["gpus"][0]["vram_bytes"] += 1
        baseline = calculate_fingerprints(document)
        updated = calculate_fingerprints(changed)
        self.assertNotEqual(baseline["hardware_sha256"], updated["hardware_sha256"])
        self.assertNotEqual(baseline["environment_sha256"], updated["environment_sha256"])

    def test_examples_reference_existing_primary_evidence(self) -> None:
        for host in ("fedora", "t5500"):
            document = load_example(host)
            for evidence in document["source_evidence"]:
                with self.subTest(host=host, evidence=evidence):
                    self.assertTrue((EVIDENCE / evidence).is_file())


if __name__ == "__main__":
    unittest.main()
