#!/usr/bin/env python3
"""Run a small, capability-gated Qwen3 calibration and emit a measured profile."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runtime_config_cli import read_json, validate_config
from runtime_config_live import LiveCheckError, check_live_gpu, configured_power_limit_watts

RATE_RE = re.compile(r"\[(?:asm-llm)\] (prefill|decode)\s*:\s*.*\(([0-9.]+) tok/s")
TOKEN_RE = re.compile(r"^GEN_TOKENS:(.*)$", re.MULTILINE)


class CalibrationError(Exception):
    """Raised when a calibration cannot safely produce a profile."""


class BudgetExceeded(CalibrationError):
    """Raised when the configured calibration time budget expires."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_int_list(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated positive integers") from exc
    if not values or any(number < 1 for number in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("thread candidates must be unique positive integers")
    return values


def parse_output(output: str) -> dict[str, Any]:
    rates = {name: float(rate) for name, rate in RATE_RE.findall(output)}
    tokens_match = TOKEN_RE.search(output)
    if set(rates) != {"prefill", "decode"} or tokens_match is None:
        raise CalibrationError("runtime output is missing throughput or generated-token records")
    token_text = tokens_match.group(1).strip()
    tokens = [] if not token_text else [int(token) for token in token_text.split(",")]
    return {
        "prefill_tokens_per_second": rates["prefill"],
        "decode_tokens_per_second": rates["decode"],
        "generated_token_ids": tokens,
    }


def candidate_config(
    template: dict[str, Any],
    model_file: Path,
    model_sha256: str,
    backend: str,
    device_uuid: str | None,
    threads: int,
    context_tokens: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    config = json.loads(json.dumps(template))
    config["model"] = {"path": str(model_file), "sha256": model_sha256}
    config["selection"] = {"backend": backend, "device_uuid": device_uuid}
    config["runtime"].update(
        {"threads": threads, "context_tokens": context_tokens, "max_new_tokens": max_new_tokens}
    )
    return config  # type: ignore[no-any-return]


def run_probe(
    binary: Path,
    model_file: Path,
    prompt_ids: str,
    threads: int,
    context_tokens: int,
    max_new_tokens: int,
    output_path: Path,
    deadline: float,
    cuda_uuid: str | None,
    cpu_affinity: str | None,
) -> dict[str, Any]:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BudgetExceeded("calibration time budget expired before the next probe")
    command = [
        str(binary),
        "-m",
        str(model_file),
        "--tokens",
        prompt_ids,
        "-n",
        str(max_new_tokens),
        "-c",
        str(context_tokens),
        "-t",
        str(threads),
        "--print-tokens",
    ]
    if cpu_affinity is not None and cuda_uuid is None:
        command = ["taskset", "-c", cpu_affinity, *command]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = cuda_uuid or ""
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=remaining, env=environment, check=False
        )
    except subprocess.TimeoutExpired as exc:
        stdout = (
            exc.stdout.decode(errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode(errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        output_path.write_text(stdout + stderr)
        raise BudgetExceeded(
            f"probe exceeded remaining calibration budget: {output_path.name}"
        ) from exc
    elapsed = time.perf_counter() - started
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    output = completed.stdout + completed.stderr
    output_path.write_text(output)
    if completed.returncode != 0:
        raise CalibrationError(f"runtime exited {completed.returncode}: {output_path.name}")
    parsed = parse_output(output)
    cpu_seconds = (usage_after.ru_utime + usage_after.ru_stime) - (
        usage_before.ru_utime + usage_before.ru_stime
    )
    parsed.update(
        {
            "wall_seconds": round(elapsed, 4),
            "process_cpu_percent": round(100.0 * cpu_seconds / elapsed, 1),
            "log": output_path.name,
        }
    )
    return parsed


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise CalibrationError("cannot summarize an empty candidate")
    prefill = sorted(run["prefill_tokens_per_second"] for run in runs)
    decode = sorted(run["decode_tokens_per_second"] for run in runs)
    middle = len(runs) // 2
    token_sequences = {tuple(run["generated_token_ids"]) for run in runs}
    return {
        "runs": runs,
        "prefill_tokens_per_second": {
            "median": prefill[middle],
            "range": [prefill[0], prefill[-1]],
        },
        "decode_tokens_per_second": {"median": decode[middle], "range": [decode[0], decode[-1]]},
        "token_sequences_consistent": len(token_sequences) == 1,
        "generated_token_ids": list(next(iter(token_sequences)))
        if len(token_sequences) == 1
        else None,
        "balanced_score": math.sqrt(prefill[middle] * decode[middle]),
    }


def run_gpu_probe(
    index: int,
    args: argparse.Namespace,
    hardware_doc: dict[str, Any],
    expected_power_limit: float,
    live_preflights: list[dict[str, Any]],
    deadline: float,
) -> dict[str, Any]:
    if args.gpu_binary is None or args.gpu_uuid is None:
        raise CalibrationError("gpu_configuration_missing_during_gpu_probe")
    try:
        live = check_live_gpu(hardware_doc, args.gpu_backend, args.gpu_uuid, expected_power_limit)
    except LiveCheckError as exc:
        raise CalibrationError(f"gpu_live_preflight_failed_before_probe_{index}:{exc}") from exc
    live_preflights.append({"stage": f"before_probe_{index}", **live})
    return run_probe(
        args.gpu_binary,
        args.model_file,
        args.prompt_ids,
        1,
        args.context_tokens,
        args.max_new_tokens,
        args.output / f"gpu-repeat-{index}.log",
        deadline,
        args.gpu_uuid,
        None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path, help="Qwen3 runtime-config v1 template"
    )
    parser.add_argument("--hardware", required=True, type=Path)
    parser.add_argument("--model-fingerprint", required=True, type=Path)
    parser.add_argument("--model-file", required=True, type=Path)
    parser.add_argument("--cpu-binary", required=True, type=Path)
    parser.add_argument("--gpu-binary", type=Path)
    parser.add_argument("--gpu-backend", choices=("cuda-volta", "cuda-sm80"), default="cuda-volta")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--gpu-lock", type=Path)
    parser.add_argument("--physical-gates", type=Path)
    parser.add_argument(
        "--source-commit", help="source revision represented by the supplied binaries"
    )
    parser.add_argument("--cpu-threads", type=parse_int_list, default=parse_int_list("1,6"))
    parser.add_argument("--cpu-repetitions", type=int, default=1)
    parser.add_argument("--gpu-repetitions", type=int, default=3)
    parser.add_argument(
        "--cpu-affinity", help="optional taskset CPU list applied to each CPU probe"
    )
    parser.add_argument(
        "--prompt-ids", required=True, help="fixed comma-separated prompt token IDs"
    )
    parser.add_argument("--context-tokens", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--budget-seconds", type=float, default=120.0)
    parser.add_argument(
        "--output", required=True, type=Path, help="new directory for raw logs and profile JSON"
    )
    args = parser.parse_args(argv)

    try:
        if args.budget_seconds <= 0 or args.cpu_repetitions < 1 or args.gpu_repetitions < 1:
            raise CalibrationError("budget and CPU/GPU repetitions must be positive")
        if args.context_tokens < 1 or args.max_new_tokens < 1:
            raise CalibrationError("context and generated token limits must be positive")
        if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", args.prompt_ids):
            raise CalibrationError("prompt IDs must be a comma-separated list of unsigned integers")
        if (
            not args.model_file.is_file()
            or not args.cpu_binary.is_file()
            or (args.gpu_binary and not args.gpu_binary.is_file())
        ):
            raise CalibrationError("model and requested runtime binaries must exist as files")
        if args.output.exists():
            raise CalibrationError(f"output path already exists: {args.output}")
        started = time.monotonic()
        deadline = started + args.budget_seconds
        model_hash = sha256_file(args.model_file)
        template = read_json(args.config)
        hardware_doc = read_json(args.hardware)
        model_doc = read_json(args.model_fingerprint)
        gates = read_json(args.physical_gates) if args.physical_gates else {}
        cpu_candidates: list[dict[str, Any]] = []
        gpu_candidate: dict[str, Any] | None = None
        cpu_preflights = []
        for threads in args.cpu_threads:
            config = candidate_config(
                template,
                args.model_file,
                model_hash,
                "cpu",
                None,
                threads,
                args.context_tokens,
                args.max_new_tokens,
            )
            result = validate_config(config, hardware_doc, model_doc, gates, model_hash, None)
            if result["status"] != "eligible":
                raise CalibrationError(
                    f"CPU {threads}-thread candidate rejected: {result['rejection_reasons']}"
                )
            cpu_preflights.append((threads, result))

        gpu_preflight = None
        if args.gpu_binary:
            if not args.gpu_uuid or not args.gpu_lock:
                raise CalibrationError("GPU calibration requires --gpu-uuid and --gpu-lock")
            gpu_config = candidate_config(
                template,
                args.model_file,
                model_hash,
                args.gpu_backend,
                args.gpu_uuid,
                1,
                args.context_tokens,
                args.max_new_tokens,
            )
            gpu_preflight = validate_config(
                gpu_config,
                hardware_doc,
                model_doc,
                gates,
                model_hash,
                [args.gpu_uuid],
            )
            if gpu_preflight["status"] != "eligible":
                raise CalibrationError(
                    f"GPU candidate rejected: {gpu_preflight['rejection_reasons']}"
                )

        lock_fd = None
        gpu_live_preflights: list[dict[str, Any]] = []
        expected_gpu_power_limit = None
        if args.gpu_binary:
            lock_fd = os.open(args.gpu_lock, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                os.close(lock_fd)
                raise CalibrationError(f"GPU lock is already held: {args.gpu_lock}") from exc

        try:
            if args.gpu_binary:
                try:
                    expected_gpu_power_limit = configured_power_limit_watts(
                        hardware_doc, args.gpu_uuid
                    )
                    live = check_live_gpu(
                        hardware_doc, args.gpu_backend, args.gpu_uuid, expected_gpu_power_limit
                    )
                except LiveCheckError as exc:
                    raise CalibrationError(f"gpu_live_preflight_failed:{exc}") from exc
                gpu_live_preflights.append({"stage": "before_calibration", **live})
                if expected_gpu_power_limit is None:
                    raise CalibrationError("gpu_configured_power_limit_unavailable")
            args.output.mkdir(parents=True)
            for threads, preflight in cpu_preflights:
                cpu_runs = [
                    run_probe(
                        args.cpu_binary,
                        args.model_file,
                        args.prompt_ids,
                        threads,
                        args.context_tokens,
                        args.max_new_tokens,
                        args.output
                        / (
                            f"cpu-threads-{threads}.log"
                            if args.cpu_repetitions == 1
                            else f"cpu-threads-{threads}-repeat-{index}.log"
                        ),
                        deadline,
                        None,
                        args.cpu_affinity,
                    )
                    for index in range(1, args.cpu_repetitions + 1)
                ]
                cpu_candidates.append(
                    {
                        "backend": "cpu",
                        "threads": threads,
                        "preflight": preflight,
                        **summarize(cpu_runs),
                    }
                )
            if args.gpu_binary:
                gpu_runs = [
                    run_gpu_probe(
                        index,
                        args,
                        hardware_doc,
                        expected_gpu_power_limit,  # type: ignore[arg-type]
                        gpu_live_preflights,
                        deadline,
                    )
                    for index in range(1, args.gpu_repetitions + 1)
                ]
                gpu_candidate = {
                    "backend": args.gpu_backend,
                    "device_uuid": args.gpu_uuid,
                    "threads": 1,
                    "preflight": gpu_preflight,
                    **summarize(gpu_runs),
                }
        finally:
            if lock_fd is not None:
                os.close(lock_fd)

        candidates = cpu_candidates + ([gpu_candidate] if gpu_candidate else [])
        cpu_sequences = {
            tuple(item["generated_token_ids"])
            for item in cpu_candidates
            if item["token_sequences_consistent"]
        }
        outputs_match = (
            all(item["token_sequences_consistent"] for item in candidates)
            and len({tuple(item["generated_token_ids"]) for item in candidates}) == 1
        )
        cross_backend_match = outputs_match if gpu_candidate is not None else None
        selectable = candidates if cross_backend_match is True else cpu_candidates
        if (
            not selectable
            or any(not item["token_sequences_consistent"] for item in selectable)
            or len(cpu_sequences) != 1
        ):
            raise CalibrationError(
                "repeatability/parity gate failed; no profile will be recommended"
            )
        recommended = max(selectable, key=lambda item: item["balanced_score"])
        cpu_binary_hash = sha256_file(args.cpu_binary)
        gpu_binary_hash = sha256_file(args.gpu_binary) if args.gpu_binary else None
        profile = {
            "schema": "llm.asm.calibrated-profile-v1",
            "policy": "manual",
            "source_commit": args.source_commit,
            "cpu_binary_sha256": cpu_binary_hash,
            "gpu_binary_sha256": gpu_binary_hash,
            "model_sha256": model_hash,
            "hardware_sha256": hardware_doc.get("fingerprints", {}).get("hardware_sha256"),
            "runtime_contract_sha256": model_doc.get("fingerprints", {}).get(
                "runtime_contract_sha256"
            ),
            "backend": recommended["backend"],
            "device_uuid": recommended.get("device_uuid"),
            "threads": recommended["threads"],
            "context_tokens": args.context_tokens,
            "max_new_tokens": args.max_new_tokens,
            "cpu_affinity": args.cpu_affinity if recommended["backend"] == "cpu" else None,
            "selection_rule": "highest geometric mean of median prefill/decode throughput among capability-eligible candidates with matching output tokens",
            "measured_candidate": recommended,
            "cross_backend_token_parity": cross_backend_match,
        }
        elapsed = time.monotonic() - started
        if elapsed > args.budget_seconds:
            raise BudgetExceeded("calibration exceeded its time budget; no profile was written")
        result = {
            "schema": "llm.asm.first-run-calibration-v1",
            "status": "complete",
            "captured_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "budget_seconds": args.budget_seconds,
            "elapsed_seconds": round(elapsed, 3),
            "source_commit": args.source_commit,
            "calibration_tool_sha256": sha256_file(Path(__file__)),
            "probe": {
                "prompt_token_ids": [int(token) for token in args.prompt_ids.split(",")],
                "context_tokens": args.context_tokens,
                "max_new_tokens": args.max_new_tokens,
                "cpu_threads": args.cpu_threads,
                "cpu_repetitions": args.cpu_repetitions,
                "cpu_affinity": args.cpu_affinity,
                "gpu_backend": args.gpu_backend if args.gpu_binary else None,
                "gpu_uuid": args.gpu_uuid if args.gpu_binary else None,
                "gpu_repetitions": args.gpu_repetitions if args.gpu_binary else 0,
                "gpu_lock": str(args.gpu_lock) if args.gpu_binary else None,
            },
            "model_file_sha256": model_hash,
            "hardware_sha256": hardware_doc.get("fingerprints", {}).get("hardware_sha256"),
            "hardware_snapshot_generated_at_utc": hardware_doc.get("generated_at_utc"),
            "model_fingerprint_sha256": model_doc.get("fingerprints", {}).get("model_sha256"),
            "cpu_binary_sha256": cpu_binary_hash,
            "gpu_binary_sha256": gpu_binary_hash,
            "candidates": candidates,
            "gpu_live_preflights": gpu_live_preflights,
            "cross_backend_token_parity": cross_backend_match,
            "recommended_profile": profile,
            "limits": [
                "bounded fixed probes only",
                "no exhaustive search",
                "GPU idleness and identity checked before each GPU probe",
                "no continuous live telemetry sampling",
                "no runtime configuration application",
            ],
        }
        (args.output / "calibration.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        (args.output / "profile.json").write_text(
            json.dumps(profile, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (CalibrationError, LiveCheckError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(
            json.dumps(
                {
                    "schema": "llm.asm.first-run-calibration-v1",
                    "status": "rejected",
                    "reason": str(exc),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
