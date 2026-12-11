#!/usr/bin/env python3
"""Run a bounded hierarchical search on one capability-validated CUDA device."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bounded_search import SearchCandidate, SearchPolicy, plan_search
from bounded_search_runner import ProbeOutcome, run_search
from first_run_calibration import (
    BudgetExceeded,
    CalibrationError,
    candidate_config,
    run_probe,
    sha256_file,
)
from runtime_config_cli import read_json, validate_config
from runtime_config_live import (
    LiveCheckError,
    check_live_gpu,
    configured_power_limit_watts,
)


def _fail(message: str) -> int:
    print(json.dumps({"status": "error", "error": message}), file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "hardware",
        "model-fingerprint",
        "model-file",
        "gpu-binary",
        "candidates",
        "gpu-lock",
        "physical-gates",
        "output",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--backend", choices=("cuda-volta", "cuda-sm80"), default="cuda-volta"
    )
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--prompt-ids", required=True)
    parser.add_argument("--context-tokens", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--budget-seconds", type=float, default=120.0)
    parser.add_argument("--max-probes", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--minimum-improvement", type=float, default=0.02)
    parser.add_argument("--plateau-patience", type=int, default=2)
    parser.add_argument("--near-best-fraction", type=float, default=0.05)
    parser.add_argument("--source-commit")
    args = parser.parse_args(argv)

    lock_fd: int | None = None
    try:
        if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.gpu_uuid):
            raise CalibrationError("gpu_uuid_invalid")
        if (
            args.context_tokens < 1
            or args.max_new_tokens < 1
            or args.budget_seconds <= 0
        ):
            raise CalibrationError("context_output_and_budget_must_be_positive")
        if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", args.prompt_ids):
            raise CalibrationError(
                "prompt_ids_must_be_comma_separated_unsigned_integers"
            )
        required = (
            args.config,
            args.hardware,
            args.model_fingerprint,
            args.model_file,
            args.gpu_binary,
            args.candidates,
            args.physical_gates,
        )
        for path in required:
            if not path.is_file():
                raise CalibrationError(f"required_file_missing:{path}")
        if args.output.exists():
            raise CalibrationError("output_path_already_exists")

        started = time.monotonic()
        template = read_json(args.config)
        hardware = read_json(args.hardware)
        model = read_json(args.model_fingerprint)
        gates = read_json(args.physical_gates)
        model_hash = sha256_file(args.model_file)
        logical_cpus = (
            hardware.get("hardware", {}).get("cpu", {}).get("logical_processors")
        )
        if (
            not isinstance(logical_cpus, int)
            or isinstance(logical_cpus, bool)
            or logical_cpus < 1
        ):
            raise CalibrationError("hardware_logical_processor_count_required")
        records = read_json(args.candidates).get("candidates")
        if (
            not isinstance(records, list)
            or not records
            or any(not isinstance(row, dict) for row in records)
        ):
            raise CalibrationError("search_candidate_list_required")

        policy = SearchPolicy(
            args.budget_seconds,
            args.max_probes,
            args.top_k,
            args.repeats,
            args.minimum_improvement,
            args.plateau_patience,
            args.near_best_fraction,
        )
        candidates: list[SearchCandidate] = []
        preflights: dict[str, dict[str, Any]] = {}
        payloads: dict[str, dict[str, Any]] = {}
        for row in records:
            candidate_id, threads, stage, estimate = (
                row.get("candidate_id"),
                row.get("threads"),
                row.get("stage"),
                row.get("estimated_seconds"),
            )
            if not isinstance(candidate_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{1,80}", candidate_id
            ):
                raise CalibrationError("candidate_id_invalid")
            if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
                raise CalibrationError(f"candidate_threads_invalid:{candidate_id}")
            if (
                not isinstance(stage, int)
                or isinstance(stage, bool)
                or not isinstance(estimate, (int, float))
                or isinstance(estimate, bool)
            ):
                raise CalibrationError(
                    f"candidate_stage_or_estimate_invalid:{candidate_id}"
                )
            if row.get("backend", args.backend) != args.backend:
                raise CalibrationError("candidate_backend_mismatch")
            config = candidate_config(
                template,
                args.model_file,
                model_hash,
                args.backend,
                args.gpu_uuid,
                threads,
                args.context_tokens,
                args.max_new_tokens,
            )
            preflight = validate_config(
                config, hardware, model, gates, model_hash, [args.gpu_uuid]
            )
            if preflight.get("status") == "eligible" and threads > logical_cpus:
                preflight["status"] = "ineligible"
                preflight.setdefault("rejection_reasons", []).append(
                    "candidate_threads_exceed_hardware_logical_processors"
                )
            preflights[candidate_id] = preflight
            payloads[candidate_id] = row
            candidates.append(
                SearchCandidate(
                    candidate_id,
                    stage,
                    float(estimate),
                    row.get("parent_id"),
                    preflight.get("status") == "eligible",
                )
            )
        plan_search(candidates, [], policy, elapsed_seconds=0.0)
        if not any(item.eligible and item.stage == 0 for item in candidates):
            raise CalibrationError("no_capability_eligible_coarse_gpu_candidates")

        lock_fd = os.open(args.gpu_lock, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CalibrationError("gpu_lock_already_held") from exc
        expected_limit = configured_power_limit_watts(hardware, args.gpu_uuid)
        live_checks: list[dict[str, Any]] = []

        def live_check(stage: str) -> None:
            try:
                result = check_live_gpu(
                    hardware, args.backend, args.gpu_uuid, expected_limit
                )
            except LiveCheckError as exc:
                raise CalibrationError(f"gpu_live_preflight_failed:{exc}") from exc
            live_checks.append({"stage": stage, **result})

        live_check("before_search")
        args.output.mkdir(parents=True)
        measurements: dict[str, list[dict[str, Any]]] = {
            item.candidate_id: [] for item in candidates
        }
        failures: dict[str, list[dict[str, Any]]] = {
            item.candidate_id: [] for item in candidates
        }
        reference_tokens: tuple[int, ...] | None = None

        def evaluate(
            candidate: SearchCandidate, repeat_index: int, timeout: float
        ) -> ProbeOutcome:
            nonlocal reference_tokens
            name = hashlib.sha256(candidate.candidate_id.encode()).hexdigest()[:12]
            log = args.output / f"probe-{name}-repeat-{repeat_index}.log"
            try:
                live_check(f"before_{candidate.candidate_id}_{repeat_index}")
                result = run_probe(
                    args.gpu_binary,
                    args.model_file,
                    args.prompt_ids,
                    payloads[candidate.candidate_id]["threads"],
                    args.context_tokens,
                    args.max_new_tokens,
                    log,
                    time.monotonic() + timeout,
                    args.gpu_uuid,
                    None,
                )
                live_check(f"after_{candidate.candidate_id}_{repeat_index}")
            except (BudgetExceeded, CalibrationError) as exc:
                failures[candidate.candidate_id].append(
                    {"repeat_index": repeat_index, "reason": str(exc)}
                )
                return ProbeOutcome(None, False)
            tokens = tuple(result["generated_token_ids"])
            if reference_tokens is None:
                reference_tokens = tokens
            prefill, decode = (
                result["prefill_tokens_per_second"],
                result["decode_tokens_per_second"],
            )
            valid = (
                tokens == reference_tokens
                and math.isfinite(prefill)
                and prefill > 0
                and math.isfinite(decode)
                and decode > 0
            )
            measurements[candidate.candidate_id].append(
                {**result, "repeat_index": repeat_index, "valid": valid}
            )
            if not valid:
                failures[candidate.candidate_id].append(
                    {
                        "repeat_index": repeat_index,
                        "reason": "token_parity_or_throughput_gate_failed",
                    }
                )
            return ProbeOutcome(math.sqrt(prefill * decode) if valid else None, valid)

        run = run_search(
            candidates,
            policy,
            evaluate,
            elapsed_before_start=time.monotonic() - started,
        )
        live_check("after_search")
        if run.plan.best_candidate_id is None:
            raise CalibrationError(
                "no_valid_gpu_candidate_met_parity_and_throughput_gates"
            )
        elapsed = time.monotonic() - started
        result = {
            "schema": "llm.asm.bounded-gpu-search-v1",
            "status": "complete"
            if run.plan.stop_reason in {"complete", "plateau"}
            else "bounded_stop",
            "captured_at_utc": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "source_commit": args.source_commit,
            "search_tool_sha256": sha256_file(Path(__file__)),
            "binary_sha256": sha256_file(args.gpu_binary),
            "model_sha256": model_hash,
            "hardware_sha256": hardware.get("fingerprints", {}).get("hardware_sha256"),
            "gpu_uuid": args.gpu_uuid,
            "configured_power_limit_watts": expected_limit,
            "budget_seconds": args.budget_seconds,
            "elapsed_seconds": round(elapsed, 3),
            "policy": asdict(policy),
            "gpu_live_checks": live_checks,
            "model_context": {
                "prompt_token_ids": [int(x) for x in args.prompt_ids.split(",")],
                "context_tokens": args.context_tokens,
                "max_new_tokens": args.max_new_tokens,
                "backend": args.backend,
            },
            "candidates": [
                {
                    **row,
                    "preflight": preflights[row["candidate_id"]],
                    "measurements": measurements[row["candidate_id"]],
                    "failures": failures[row["candidate_id"]],
                }
                for row in records
            ],
            "observations": [asdict(item) for item in run.observations],
            "search": asdict(run.plan),
        }
        if elapsed > args.budget_seconds:
            raise CalibrationError("search_exceeded_wall_time_budget")
        (args.output / "search.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "complete" else 1
    except (
        CalibrationError,
        LiveCheckError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
    ) as exc:
        return _fail(str(exc))
    finally:
        if lock_fd is not None:
            os.close(lock_fd)


if __name__ == "__main__":
    raise SystemExit(main())
