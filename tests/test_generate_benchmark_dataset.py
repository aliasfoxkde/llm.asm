#!/usr/bin/env python3
"""Tests for generate_benchmark_dataset.py"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from generate_benchmark_dataset import generate_dataset  # noqa: E402


def _make_manifest(
    run_id: str, trust_label: str, created_at: str = "2026-12-09T12:00:00Z"
) -> dict:
    """Build a minimal valid manifest dict."""
    return {
        "schema_version": "llm.asm.public-run/v1",
        "run_id": run_id,
        "created_at": created_at,
        "protocol": {"id": "test", "version": "1.0"},
        "suite": {"id": "test-suite", "version": "1.0", "scenario": "test"},
        "runtime": {"name": "test", "version": "1.0", "commit": "abc"},
        "model": {"id": "test-model", "revision": "v1", "quantization": "q8_0"},
        "deployment": {
            "mode": "native_host",
            "backend": "cpu_simd",
            "locality": "local",
        },
        "hardware": {
            "cpu": {"vendor": "T", "model": "C", "isa": "avx2"},
            "memory_gib": 16,
        },
        "workload": {
            "input_tokens": 128,
            "requested_output_tokens": 128,
            "concurrency": 1,
        },
        "status": "completed",
        "validation": {"trust_label": trust_label, "trust_label_timestamp": created_at},
    }


def test_generate_dataset_filters_by_trust_label():
    """Default min_trust_label=protocol-valid excludes submitted records."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_dir = Path(tmpdir) / "in"
        output_dir = Path(tmpdir) / "out"
        input_dir.mkdir()

        # Write one of each trust label
        (input_dir / "submitted.json").write_text(
            json.dumps(_make_manifest("a" * 64, "submitted"))
        )
        (input_dir / "protocol_valid.json").write_text(
            json.dumps(_make_manifest("b" * 64, "protocol-valid"))
        )
        (input_dir / "reproduced.json").write_text(
            json.dumps(_make_manifest("c" * 64, "reproduced"))
        )

        dataset = generate_dataset(input_dir, output_dir)

        # submitted (level 0) excluded; protocol-valid (1) and reproduced (2) included
        assert dataset["record_count"] == 2
        run_ids = {r["run_id"] for r in dataset["records"]}
        assert run_ids == {"b" * 64, "c" * 64}


def test_generate_dataset_min_trust_submitted_includes_all():
    """min_trust_label=submitted includes all records."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_dir = Path(tmpdir) / "in"
        output_dir = Path(tmpdir) / "out"
        input_dir.mkdir()

        (input_dir / "submitted.json").write_text(
            json.dumps(_make_manifest("a" * 64, "submitted"))
        )
        (input_dir / "attested.json").write_text(
            json.dumps(_make_manifest("d" * 64, "attested"))
        )

        dataset = generate_dataset(input_dir, output_dir, min_trust_label="submitted")

        assert dataset["record_count"] == 2


def test_generate_dataset_deduplicates_by_run_id():
    """Duplicate run_ids are collapsed to a single record."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_dir = Path(tmpdir) / "in"
        output_dir = Path(tmpdir) / "out"
        input_dir.mkdir()

        dup_id = "e" * 64
        (input_dir / "first.json").write_text(
            json.dumps(_make_manifest(dup_id, "protocol-valid"))
        )
        (input_dir / "second.json").write_text(
            json.dumps(_make_manifest(dup_id, "protocol-valid"))
        )

        dataset = generate_dataset(input_dir, output_dir)

        assert dataset["record_count"] == 1


def test_generate_dataset_deterministic_sort():
    """Records are sorted by run_id for deterministic output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_dir = Path(tmpdir) / "in"
        output_dir = Path(tmpdir) / "out"
        input_dir.mkdir()

        # Write in reverse order
        (input_dir / "z.json").write_text(
            json.dumps(_make_manifest("f" * 64, "protocol-valid"))
        )
        (input_dir / "a.json").write_text(
            json.dumps(_make_manifest("0" * 64, "protocol-valid"))
        )

        dataset = generate_dataset(input_dir, output_dir)

        run_ids = [r["run_id"] for r in dataset["records"]]
        assert run_ids == sorted(run_ids)


def test_generate_dataset_writes_all_output_files():
    """dataset.json, index.json and provenance.json are all written."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_dir = Path(tmpdir) / "in"
        output_dir = Path(tmpdir) / "out"
        input_dir.mkdir()

        (input_dir / "m.json").write_text(
            json.dumps(_make_manifest("9" * 64, "protocol-valid"))
        )

        generate_dataset(input_dir, output_dir)

        assert (output_dir / "dataset.json").exists()
        assert (output_dir / "index.json").exists()
        assert (output_dir / "provenance.json").exists()

        index = json.loads((output_dir / "index.json").read_text())
        assert index["record_count"] == 1
        assert index["run_ids"] == ["9" * 64]

        provenance = json.loads((output_dir / "provenance.json").read_text())
        assert len(provenance) == 1
        assert provenance[0]["run_id"] == "9" * 64


def test_generate_dataset_custom_version():
    """Custom version string is honored."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_dir = Path(tmpdir) / "in"
        output_dir = Path(tmpdir) / "out"
        input_dir.mkdir()

        (input_dir / "m.json").write_text(
            json.dumps(_make_manifest("8" * 64, "protocol-valid"))
        )

        dataset = generate_dataset(input_dir, output_dir, version="dataset-v9.9.9")

        assert dataset["dataset_version"] == "dataset-v9.9.9"


def test_generate_dataset_skips_invalid_json():
    """Malformed JSON files are skipped without crashing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_dir = Path(tmpdir) / "in"
        output_dir = Path(tmpdir) / "out"
        input_dir.mkdir()

        (input_dir / "good.json").write_text(
            json.dumps(_make_manifest("7" * 64, "protocol-valid"))
        )
        (input_dir / "bad.json").write_text("{not valid json")

        dataset = generate_dataset(input_dir, output_dir)

        assert dataset["record_count"] == 1


def test_generate_dataset_with_real_fixtures():
    """Integration test against the committed fixtures directory."""
    fixtures = Path(__file__).parent.parent / "docs" / "formats" / "fixtures"
    if not fixtures.exists():
        pytest.skip("fixtures directory not present")

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        dataset = generate_dataset(fixtures, output_dir)

        # Fixtures: submitted, protocol-valid, reproduced -> 2 pass default filter
        assert dataset["record_count"] == 2


def test_generate_dataset_main_missing_args(monkeypatch):
    """main() exits 1 with fewer than 3 arguments."""
    from generate_benchmark_dataset import main

    monkeypatch.setattr(sys, "argv", ["generate_benchmark_dataset.py"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_generate_dataset_main_missing_input(monkeypatch):
    """main() exits 2 when input directory does not exist."""
    from generate_benchmark_dataset import main

    monkeypatch.setattr(
        sys, "argv", ["generate_benchmark_dataset.py", "/nonexistent_dir", "/tmp/out"]
    )
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_generate_dataset_main_input_not_directory(monkeypatch, tmp_path):
    """main() exits 2 when input path is a file, not a directory."""
    from generate_benchmark_dataset import main

    a_file = tmp_path / "file.txt"
    a_file.write_text("not a dir")
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_benchmark_dataset.py", str(a_file), str(tmp_path / "out")],
    )
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_generate_dataset_main_success(monkeypatch, tmp_path):
    """main() generates a dataset from a valid input directory."""
    import json
    from generate_benchmark_dataset import main

    input_dir = tmp_path / "in"
    input_dir.mkdir()
    manifest = {
        "run_id": "a" * 64,
        "validation": {"trust_label": "protocol-valid"},
        "created_at": "2026-12-09T12:00:00Z",
    }
    (input_dir / "m.json").write_text(json.dumps(manifest))
    output_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["generate_benchmark_dataset.py", str(input_dir), str(output_dir)]
    )
    main()
    assert (output_dir / "dataset.json").exists()
