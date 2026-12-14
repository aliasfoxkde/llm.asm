#!/usr/bin/env python3
"""Calibrate, recommend, and launch one validated Qwen3 runtime profile."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import first_run_calibration
import runtime_config_cli
import runtime_config_runner
from runtime_config_cli import read_json
from runtime_config_live import configured_power_limit_watts


class AutomaticWorkflowError(ValueError):
    """Raised when a workflow stage fails or returns malformed evidence."""


def _run_json_stage(
    stage: str,
    entrypoint: Callable[[list[str]], int],
    arguments: list[str],
    record_path: Path,
    result_path: Path | None = None,
) -> dict[str, Any]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        return_code = entrypoint(arguments)
    raw_stdout = stdout.getvalue()
    try:
        result = json.loads(raw_stdout)
    except json.JSONDecodeError:
        result = None
    record = {
        "stage": stage,
        "return_code": return_code,
        "result": result,
        "stdout": raw_stdout if result is None else None,
        "stderr": stderr.getvalue(),
    }
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if result_path is not None and isinstance(result, dict):
        result_path.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if return_code != 0:
        if (
            stage == "application"
            and isinstance(result, dict)
            and result.get("application") == "applied"
        ):
            return result
        raise AutomaticWorkflowError(f"{stage}_failed:{return_code}")
    if result is None or not isinstance(result, dict):
        raise AutomaticWorkflowError(f"{stage}_returned_invalid_json")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--hardware", required=True, type=Path)
    parser.add_argument("--model-fingerprint", required=True, type=Path)
    parser.add_argument("--model-file", required=True, type=Path)
    parser.add_argument("--cpu-binary", required=True, type=Path)
    parser.add_argument("--gpu-binary", type=Path)
    parser.add_argument("--gpu-backend", choices=("cuda-volta", "cuda-sm80"), default="cuda-volta")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--gpu-lock", type=Path)
    parser.add_argument("--physical-gates", type=Path)
    parser.add_argument("--source-commit")
    parser.add_argument("--cpu-threads", default="1,6", help="comma-separated thread candidates")
    parser.add_argument("--cpu-repetitions", type=int, default=1)
    parser.add_argument("--gpu-repetitions", type=int, default=3)
    parser.add_argument(
        "--prompt-ids", required=True, help="fixed comma-separated calibration token IDs"
    )
    parser.add_argument("--prompt", required=True, help="request sent to the selected runtime")
    parser.add_argument("--context-tokens", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--budget-seconds", type=float, default=120)
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new directory for calibration and workflow records",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="calibrate and recommend, but do not launch inference",
    )
    args = parser.parse_args(argv)

    created_output = False
    try:
        if args.gpu_binary and (not args.gpu_uuid or not args.gpu_lock):
            raise AutomaticWorkflowError("gpu_binary_requires_uuid_and_lock")
        if not args.gpu_binary and (args.gpu_uuid or args.gpu_lock):
            raise AutomaticWorkflowError("gpu_uuid_or_lock_without_gpu_binary")
        if not args.prompt.strip():
            raise AutomaticWorkflowError("prompt_required")
        if args.output.exists():
            raise AutomaticWorkflowError(f"output_path_already_exists:{args.output}")
        args.output.mkdir(parents=True)
        created_output = True

        config = read_json(args.config)
        model_path = Path(config.get("model", {}).get("path", ""))
        if not model_path.is_absolute():
            model_path = Path.cwd() / model_path
        if not args.model_file.is_file() or model_path.resolve() != args.model_file.resolve():
            raise AutomaticWorkflowError("config_model_path_does_not_match_model_file")
        if runtime_config_cli.file_sha256(args.model_file) != config.get("model", {}).get("sha256"):
            raise AutomaticWorkflowError("config_model_sha256_does_not_match_model_file")
        config["selection"] = {"backend": "cpu", "device_uuid": None}
        config["runtime"]["context_tokens"] = args.context_tokens
        config["runtime"]["max_new_tokens"] = args.max_new_tokens
        config_file = args.output / "automatic-config.json"
        config_file.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        calibration_dir = args.output / "calibration"
        calibration_args = [
            "--config",
            str(config_file),
            "--hardware",
            str(args.hardware),
            "--model-fingerprint",
            str(args.model_fingerprint),
            "--model-file",
            str(args.model_file),
            "--cpu-binary",
            str(args.cpu_binary),
            "--cpu-threads",
            args.cpu_threads,
            "--cpu-repetitions",
            str(args.cpu_repetitions),
            "--prompt-ids",
            args.prompt_ids,
            "--context-tokens",
            str(args.context_tokens),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--budget-seconds",
            str(args.budget_seconds),
            "--output",
            str(calibration_dir),
        ]
        if args.gpu_binary:
            calibration_args.extend(
                [
                    "--gpu-binary",
                    str(args.gpu_binary),
                    "--gpu-backend",
                    args.gpu_backend,
                    "--gpu-uuid",
                    args.gpu_uuid,
                    "--gpu-lock",
                    str(args.gpu_lock),
                    "--gpu-repetitions",
                    str(args.gpu_repetitions),
                ]
            )
        if args.physical_gates:
            calibration_args.extend(["--physical-gates", str(args.physical_gates)])
        if args.source_commit:
            calibration_args.extend(["--source-commit", args.source_commit])
        calibration_result = _run_json_stage(
            "calibration",
            first_run_calibration.main,
            calibration_args,
            args.output / "calibration-stage.json",
        )
        if calibration_result.get("status") != "complete":
            raise AutomaticWorkflowError("calibration_did_not_complete")

        calibration_file = calibration_dir / "calibration.json"
        recommendation_file = args.output / "recommendation.json"
        recommendation_args = [
            "recommend",
            "--config",
            str(config_file),
            "--hardware",
            str(args.hardware),
            "--model-fingerprint",
            str(args.model_fingerprint),
            "--calibration",
            str(calibration_file),
            "--cpu-binary",
            str(args.cpu_binary),
        ]
        if args.gpu_binary:
            recommendation_args.extend(
                ["--gpu-binary", str(args.gpu_binary), "--visible-gpu-uuid", args.gpu_uuid]
            )
        if args.physical_gates:
            recommendation_args.extend(["--physical-gates", str(args.physical_gates)])
        recommendation = _run_json_stage(
            "recommendation",
            runtime_config_cli.main,
            recommendation_args,
            args.output / "recommendation-stage.json",
            recommendation_file,
        )
        if recommendation.get("status") != "selected" or not isinstance(
            recommendation.get("selected_profile"), dict
        ):
            raise AutomaticWorkflowError("recommendation_has_no_selected_profile")

        profile = recommendation["selected_profile"]
        runtime_binary = args.cpu_binary if profile.get("backend") == "cpu" else args.gpu_binary
        if runtime_binary is None:
            raise AutomaticWorkflowError("selected_runtime_binary_missing")
        runner_args = [
            "--recommendation",
            str(recommendation_file),
            "--calibration",
            str(calibration_file),
            "--hardware",
            str(args.hardware),
            "--model-fingerprint",
            str(args.model_fingerprint),
            "--runtime-binary",
            str(runtime_binary),
            "--prompt",
            args.prompt,
            "--timeout-seconds",
            str(args.timeout_seconds),
        ]
        if args.physical_gates:
            runner_args.extend(["--physical-gates", str(args.physical_gates)])
        if args.plan_only:
            runner_result = _run_json_stage(
                "application_plan",
                runtime_config_runner.main,
                runner_args,
                args.output / "application-stage.json",
                args.output / "application.json",
            )
        else:
            runner_args.append("--execute")
            if profile.get("backend") != "cpu":
                if not args.gpu_lock:
                    raise AutomaticWorkflowError("selected_gpu_profile_requires_lock")
                hardware = read_json(args.hardware)
                expected_limit = configured_power_limit_watts(hardware, profile.get("device_uuid"))
                runner_args.extend(
                    [
                        "--gpu-lock",
                        str(args.gpu_lock),
                        "--expected-power-limit-watts",
                        str(expected_limit),
                    ]
                )
            runner_result = _run_json_stage(
                "application",
                runtime_config_runner.main,
                runner_args,
                args.output / "application-stage.json",
                args.output / "application.json",
            )

        final = {
            "schema": "llm.asm.automatic-runtime-v1",
            "status": runner_result.get("status"),
            "mode": "automatic",
            "application": runner_result.get("application"),
            "selected_profile": profile,
            "decision_reasons": recommendation.get("decision_reasons", []),
            "calibration": str(calibration_file),
            "recommendation": str(recommendation_file),
            "application_record": str(args.output / "application.json"),
            "plan_only": args.plan_only,
        }
        (args.output / "automatic-result.json").write_text(
            json.dumps(final, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(final, indent=2, sort_keys=True))
        if runner_result.get("status") == "runtime_failed":
            return int(runner_result.get("runtime_exit_code", 1)) or 1
        return 0
    except (AutomaticWorkflowError, OSError, ValueError, json.JSONDecodeError) as exc:
        failure = {
            "schema": "llm.asm.automatic-runtime-v1",
            "status": "rejected",
            "application": "not_applied",
            "reason": str(exc),
        }
        if created_output and args.output.exists() and args.output.is_dir():
            (args.output / "failure.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(failure, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
