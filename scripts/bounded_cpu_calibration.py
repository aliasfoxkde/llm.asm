#!/usr/bin/env python3
"""Run a capability-gated bounded search over the supported Qwen3 CPU route."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def _candidate_records(path: Path) -> list[dict[str, Any]]:
    document = read_json(path)
    if not isinstance(document, dict):
        raise CalibrationError("search_candidate_document_must_be_object")
    records = document.get("candidates")
    if not isinstance(records, list) or not records:
        raise CalibrationError("search_candidate_list_required")
    if any(not isinstance(item, dict) for item in records):
        raise CalibrationError("search_candidate_records_must_be_objects")
    return records


def _candidate_id(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise CalibrationError("candidate_id_must_be_1_to_80_safe_characters")
    return value


def _policy(args: argparse.Namespace) -> SearchPolicy:
    return SearchPolicy(
        budget_seconds=args.budget_seconds,
        max_probes=args.max_probes,
        top_k=args.top_k,
        promising_repeats=args.repeats,
        minimum_improvement=args.minimum_improvement,
        plateau_patience=args.plateau_patience,
        near_best_fraction=args.near_best_fraction,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--hardware", required=True, type=Path)
    parser.add_argument("--model-fingerprint", required=True, type=Path)
    parser.add_argument("--model-file", required=True, type=Path)
    parser.add_argument("--cpu-binary", required=True, type=Path)
    parser.add_argument(
        "--candidates",
        required=True,
        type=Path,
        help="JSON candidate graph with ID, stage, threads, estimate and parent ID",
    )
    parser.add_argument("--prompt-ids", required=True)
    parser.add_argument("--context-tokens", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--cpu-affinity")
    parser.add_argument("--budget-seconds", type=float, default=120.0)
    parser.add_argument("--max-probes", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--minimum-improvement", type=float, default=0.02)
    parser.add_argument("--plateau-patience", type=int, default=2)
    parser.add_argument("--near-best-fraction", type=float, default=0.05)
    parser.add_argument("--source-commit")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        if args.context_tokens < 1 or args.max_new_tokens < 1:
            raise CalibrationError("context_and_output_limits_must_be_positive")
        if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", args.prompt_ids):
            raise CalibrationError(
                "prompt_ids_must_be_comma_separated_unsigned_integers"
            )
        if args.output.exists():
            raise CalibrationError(f"output_path_already_exists:{args.output}")
        for path in (
            args.config,
            args.hardware,
            args.model_fingerprint,
            args.model_file,
            args.cpu_binary,
            args.candidates,
        ):
            if not path.is_file():
                raise CalibrationError(f"required_file_missing:{path}")

        started = time.monotonic()
        model_hash = sha256_file(args.model_file)
        template = read_json(args.config)
        hardware_doc = read_json(args.hardware)
        model_doc = read_json(args.model_fingerprint)
        logical_processors = (
            hardware_doc.get("hardware", {}).get("cpu", {}).get("logical_processors")
        )
        if (
            not isinstance(logical_processors, int)
            or isinstance(logical_processors, bool)
            or logical_processors < 1
        ):
            raise CalibrationError("hardware_logical_processor_count_required")
        records = _candidate_records(args.candidates)
        search_policy = _policy(args)
        probe_candidates: list[SearchCandidate] = []
        preflights: dict[str, dict[str, Any]] = {}
        payloads: dict[str, dict[str, Any]] = {}

        for record in records:
            candidate_id = _candidate_id(record.get("candidate_id"))
            threads = record.get("threads")
            stage = record.get("stage")
            estimate = record.get("estimated_seconds")
            if not isinstance(stage, int) or isinstance(stage, bool):
                raise CalibrationError(
                    f"candidate_stage_must_be_integer:{candidate_id}"
                )
            if not isinstance(estimate, (int, float)) or isinstance(estimate, bool):
                raise CalibrationError(
                    f"candidate_estimate_must_be_numeric:{candidate_id}"
                )
            if "backend" in record and record["backend"] != "cpu":
                raise CalibrationError("bounded_cpu_search_accepts_cpu_candidates_only")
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
            preflight = validate_config(
                config,
                hardware_doc,
                model_doc,
                {},
                model_hash,
                None,
            )
            if (
                preflight.get("status") == "eligible"
                and isinstance(threads, int)
                and not isinstance(threads, bool)
                and threads > logical_processors
            ):
                preflight["status"] = "ineligible"
                preflight.setdefault("rejection_reasons", []).append(
                    "candidate_threads_exceed_hardware_logical_processors"
                )
            preflights[candidate_id] = preflight
            payloads[candidate_id] = record
            probe_candidates.append(
                SearchCandidate(
                    candidate_id=candidate_id,
                    stage=stage,
                    estimated_seconds=float(estimate),
                    parent_id=record.get("parent_id"),
                    eligible=preflight.get("status") == "eligible",
                )
            )

        plan_search(probe_candidates, [], search_policy, elapsed_seconds=0.0)
        if not any(
            candidate.eligible and candidate.stage == 0
            for candidate in probe_candidates
        ):
            raise CalibrationError("no_capability_eligible_coarse_cpu_candidates")

        args.output.mkdir(parents=True)
        measurements: dict[str, list[dict[str, Any]]] = {
            candidate.candidate_id: [] for candidate in probe_candidates
        }
        failures: dict[str, list[dict[str, Any]]] = {
            candidate.candidate_id: [] for candidate in probe_candidates
        }
        reference_tokens: tuple[int, ...] | None = None

        def evaluate(
            candidate: SearchCandidate,
            repeat_index: int,
            timeout_seconds: float,
        ) -> ProbeOutcome:
            nonlocal reference_tokens
            metadata = payloads[candidate.candidate_id]
            token = hashlib.sha256(candidate.candidate_id.encode()).hexdigest()[:12]
            log_path = args.output / f"probe-{token}-repeat-{repeat_index}.log"
            try:
                result = run_probe(
                    args.cpu_binary,
                    args.model_file,
                    args.prompt_ids,
                    metadata["threads"],
                    args.context_tokens,
                    args.max_new_tokens,
                    log_path,
                    time.monotonic() + timeout_seconds,
                    None,
                    args.cpu_affinity,
                )
            except BudgetExceeded as exc:
                failures[candidate.candidate_id].append(
                    {"repeat_index": repeat_index, "reason": str(exc)}
                )
                return ProbeOutcome(None, valid=False)
            except CalibrationError as exc:
                failures[candidate.candidate_id].append(
                    {"repeat_index": repeat_index, "reason": str(exc)}
                )
                return ProbeOutcome(None, valid=False)

            tokens = tuple(result["generated_token_ids"])
            if reference_tokens is None:
                reference_tokens = tokens
            valid = tokens == reference_tokens
            prefill = result["prefill_tokens_per_second"]
            decode = result["decode_tokens_per_second"]
            valid = (
                valid
                and math.isfinite(prefill)
                and prefill > 0
                and math.isfinite(decode)
                and decode > 0
            )
            score = math.sqrt(prefill) * math.sqrt(decode) if valid else None
            result_record = {**result, "repeat_index": repeat_index, "valid": valid}
            measurements[candidate.candidate_id].append(result_record)
            if not valid:
                failures[candidate.candidate_id].append(
                    {
                        "repeat_index": repeat_index,
                        "reason": "output_parity_or_positive_throughput_gate_failed",
                    }
                )
            return ProbeOutcome(score, valid=valid)

        run = run_search(
            probe_candidates,
            search_policy,
            evaluate,
            elapsed_before_start=time.monotonic() - started,
        )
        elapsed = time.monotonic() - started
        report = {
            "schema": "llm.asm.bounded-cpu-search-v1",
            "status": "complete"
            if run.plan.stop_reason in {"complete", "plateau"}
            else "bounded_stop",
            "captured_at_utc": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "source_commit": args.source_commit,
            "search_tool_sha256": sha256_file(Path(__file__)),
            "model_sha256": model_hash,
            "hardware_sha256": hardware_doc.get("fingerprints", {}).get(
                "hardware_sha256"
            ),
            "model_fingerprint_sha256": model_doc.get("fingerprints", {}).get(
                "model_sha256"
            ),
            "cpu_binary_sha256": sha256_file(args.cpu_binary),
            "budget_seconds": args.budget_seconds,
            "elapsed_seconds": round(elapsed, 3),
            "policy": asdict(search_policy),
            "probe": {
                "prompt_token_ids": [
                    int(token) for token in args.prompt_ids.split(",")
                ],
                "context_tokens": args.context_tokens,
                "max_new_tokens": args.max_new_tokens,
                "cpu_affinity": args.cpu_affinity,
            },
            "candidates": [
                {
                    **record,
                    "preflight": preflights[record["candidate_id"]],
                    "measurements": measurements[record["candidate_id"]],
                    "failures": failures[record["candidate_id"]],
                }
                for record in records
            ],
            "observations": [asdict(observation) for observation in run.observations],
            "best_candidate_id": run.plan.best_candidate_id,
            "near_best_candidate_ids": list(run.plan.near_best_candidate_ids),
            "stop_reason": run.plan.stop_reason,
            "remaining_seconds": run.plan.remaining_seconds,
            "limits": [
                "CPU candidates only",
                "capability-preflighted before execution",
                "CPU-only CUDA visibility",
                "no profile application",
            ],
        }
        (args.output / "search.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except (
        CalibrationError,
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(
            json.dumps(
                {
                    "schema": "llm.asm.bounded-cpu-search-v1",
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
