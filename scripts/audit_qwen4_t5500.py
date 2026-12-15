#!/usr/bin/env python3
"""Read-only inventory of staged Qwen4 artifacts and existing T5500 results."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
from pathlib import Path
from statistics import median

MODEL_FIELDS = (
    "architectures",
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "num_experts",
    "num_experts_per_tok",
    "vocab_size",
    "torch_dtype",
)
BENCHMARK_FILES = (
    "qwen4-sweep-2026-12-04.json",
    "qwen4-context-sweep-2026-12-04.json",
    "qwen4-one-meg-context-2026-12-04.json",
    "qwen4-slots-64k-sweep-2026-12-04.json",
)
PERF_FILES = (
    "iq4-fixed-none-perf.jsonl",
    "iq4-fixed-mtp1-perf.jsonl",
    "iq4-fixed-mtp2-perf.jsonl",
    "iq4-no-draft-perf.jsonl",
)


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def model_config(path: Path) -> dict:
    if not path.is_file():
        return {"present": False}
    config = read_json(path)
    summary = {key: config.get(key) for key in MODEL_FIELDS if key in config}
    for key in ("text_config", "vision_config"):
        nested = config.get(key)
        if isinstance(nested, dict):
            summary[key] = {field: nested[field] for field in MODEL_FIELDS if field in nested}
    return {"present": True, **summary}


def model_files(root: Path) -> list[dict]:
    files = []
    for current, dirs, names in os.walk(root):
        depth = len(Path(current).relative_to(root).parts)
        dirs[:] = [name for name in dirs if name != ".cache" and depth < 5]
        for name in names:
            path = Path(current, name)
            if path.suffix.lower() not in {".gguf", ".gguf_file", ".safetensors"}:
                continue
            try:
                files.append(
                    {
                        "path": str(path.relative_to(root)),
                        "size_bytes": path.stat().st_size,
                        "symlink_target": os.readlink(path) if path.is_symlink() else None,
                    }
                )
            except OSError as error:
                files.append({"path": str(path.relative_to(root)), "stat_error": str(error)})
    return sorted(files, key=lambda item: item["path"])


def cached_snapshot(root: Path) -> dict:
    model_dir = root / "UD-Q3_K_XL"
    trees = sorted((model_dir / ".cache/huggingface/trees").glob("*.json"))
    result = {"repo_revision": None, "shards": []}  # type: ignore[var-annotated]
    for tree_path in trees:
        tree = read_json(tree_path)
        revision = tree_path.stem
        for relpath, metadata in tree.get("files", {}).items():
            if "UD-Q3_K_XL-0000" not in relpath:
                continue
            result["repo_revision"] = revision  # type: ignore[assignment]
            result["shards"].append(  # type: ignore[union-attr]
                {
                    "path": relpath,
                    "size_bytes": metadata.get("size"),
                    "git_blob_id": metadata.get("blob_id"),
                }
            )
    download_dir = model_dir / ".cache/huggingface/download/UD-Q3_K_XL"
    for metadata_path in sorted(download_dir.glob("*.metadata")):
        lines = metadata_path.read_text(encoding="utf-8").splitlines()
        result.setdefault("download_metadata", []).append(  # type: ignore[union-attr]
            {
                "file": metadata_path.name.removesuffix(".metadata"),
                "repo_revision": lines[0] if lines else None,
                "etag": lines[1] if len(lines) > 1 else None,
            }
        )
    return result


def current_gpus() -> list[dict] | None:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None
    devices = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 7:
            continue
        devices.append(
            {
                "index": int(fields[0]),
                "name": fields[1],
                "memory_used_mib": fields[2],
                "memory_total_mib": fields[3],
                "utilization_percent": fields[4],
                "temperature_c": fields[5],
                "power_w": fields[6],
            }
        )
    return devices


def historical_sweeps(root: Path) -> list[dict]:
    results = []
    for name in BENCHMARK_FILES:
        path = root / name
        if not path.is_file():
            continue
        rows = read_json(path)
        if not isinstance(rows, list):
            rows = [rows]
        rows = [row for row in rows if isinstance(row, dict)]
        selected = max(rows, key=lambda row: row.get("aggregate_tps", 0), default={})  # type: ignore[var-annotated]
        fields = (
            "parallel",
            "context_per_slot",
            "tensor_split",
            "gpu_layers",
            "cache",
            "spec",
            "draft",
            "batch",
            "ubatch",
            "kv_unified",
            "aggregate_tps",
            "mean_latency_s",
            "elapsed_s",
            "gpu",
        )
        results.append(
            {
                "file": name,
                "record_count": len(rows),
                "selection": "highest aggregate_tps"
                if "aggregate_tps" in selected
                else "only record",
                "selected": {field: selected[field] for field in fields if field in selected},
                "acceptance_field_empty": not bool(selected.get("acceptance")),
            }
        )
    return results


def historical_decode(root: Path) -> list[dict]:
    results = []
    for name in PERF_FILES:
        path = root / "tuning-20261205" / name
        if not path.is_file():
            continue
        values = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rate = row.get("timings", {}).get("predicted_per_second")
            if isinstance(rate, (int, float)):
                values.append(float(rate))
        results.append(
            {
                "file": name,
                "valid_repetitions": len(values),
                "decode_tokens_per_second": values,
                "median_decode_tokens_per_second": median(values) if values else None,
            }
        )
    return results


def quality_runs(root: Path) -> list[dict]:
    results = []
    for name in ("mmlu100-iq4-mtp1.json", "mmlu100-bf16-mtp1.json"):
        path = root / "tuning-20261205" / name
        if not path.is_file():
            continue
        run = read_json(path)
        results.append(
            {
                "file": name,
                **{
                    key: run.get(key)
                    for key in (
                        "label",
                        "dataset",
                        "revision",
                        "seed",
                        "score",
                        "count",
                        "accuracy",
                    )
                },
                "raw_responses_included": False,
            }
        )
    return results


def audit(root: Path) -> dict:
    root = root.resolve(strict=True)
    return {
        "format": "qwen4-t5500-artifact-audit-v1",
        "observed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": platform.node(),
        "root": str(root),
        "read_only": True,
        "weights_read_or_hashed": False,
        "gpu_workload_started": False,
        "active_quantization": "UD-Q3_K_XL",
        "active_shards": [
            {
                "path": str(path.relative_to(root)),
                "resolved_path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted((root / "active").glob("model-*.gguf"))
        ],
        "cached_model_source": cached_snapshot(root),
        "configs": {
            "hf": model_config(root / "target-hf/config.json"),
            "gguf_compat": model_config(root / "target-gguf-compat/config.json"),
        },
        "model_files": model_files(root),
        "current_gpu_snapshot": current_gpus(),
        "historical_two_gpu_sweeps": historical_sweeps(root),
        "historical_decode_runs": historical_decode(root),
        "historical_mmlu_pro_runs": quality_runs(root),
        "limitations": [
            "Historical result files are existing user artifacts and were not reproduced by this audit.",
            "Historical rows do not contain a complete build/source/hardware manifest.",
            "The 64-character Hugging Face cache ETags were recorded but not independently verified against a full-file SHA-256 read.",
            "The repository T5500 physical GPU safety gate remains separate from this metadata inventory.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
