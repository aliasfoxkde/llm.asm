#!/usr/bin/env python3
"""Run the pinned, CPU-only MMLU-Pro comparison against llama-server."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DATASET_SHA256 = "e4e09750e7ab2c69054d6684de163c8fe9f136922e2eafc34bc941f3410ff75f"
SOURCE_REVISION = "72a780e6a6b5e64aee96379f67765760003d7948"
OPTION_RE = re.compile(r"(?:Answer:\s*)?([A-J])[.!]?\Z")
ARM_IDS = ("qwen4_iq3_xxs_base", "qwen4_iq3_xxs_pi_agent_v2", "inkling_iq3_s_base")
REASONING_EFFORT_BY_ARM = {
    "qwen4_iq3_xxs_base": "off",
    "qwen4_iq3_xxs_pi_agent_v2": "off",
    "inkling_iq3_s_base": "none",
}
PREFLIGHT_PROMPT = (
    "Which equation is true?\nA. 1 + 1 = 3\nB. 1 + 1 = 2\n"
    "C. 1 + 1 = 4\nD. 1 + 1 = 0\nChoose one option."
)
ARTIFACT_SHA256 = {
    "qwen4_iq3_xxs_base": "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d",
    "qwen4_iq3_xxs_ngram": "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
    "qwen4_pi_agent_v2": "60e8210a52ea7fb179b1a6449bf54a0f45d83e1d7344539887be03f1e584826e",
    "inkling_iq3_s_base": "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
}


def run_settings(max_tokens: int, context: int = 8192) -> dict[str, Any]:
    return {
        "threads": 6,
        "threads_batch": 6,
        "threads_http": 1,
        "gpu_layers": 0,
        "context": context,
        "batch": 512,
        "ubatch": 128,
        "kv": "f16",
        "flash_attention": False,
        "parallel_sequences": 1,
        "temperature": 0.0,
        "top_p": 1.0,
        "reasoning_effort_by_arm": REASONING_EFFORT_BY_ARM,
        "output_grammar": "root ::= [A-{last_available_option}] per item",
        "seed": 42,
        "max_tokens": max_tokens,
        "request_timeout_seconds": 3600,
        "cache_prompt": False,
        "stream": False,
    }


def validate_resume_manifest(
    manifest: dict[str, Any], expected_pins: dict[str, Any]
) -> None:
    if manifest.get("status") != "running":
        raise ValueError("resume requires a run manifest with status 'running'")
    for key, value in expected_pins.items():
        if key not in manifest:
            raise ValueError(f"resume manifest is missing required pin {key}")
        if manifest[key] != value:
            raise ValueError(f"resume pin mismatch for {key}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_items(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"dataset SHA-256 mismatch: {actual_sha256}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload["items"]
    if len(items) != 100 or len({item["id"] for item in items}) != 100:
        raise ValueError("expected exactly 100 unique question IDs")
    for item in items:
        options = item["options"]
        answer_index = ord(item["answer"]) - ord("A")
        if not 4 <= len(options) <= 10 or not 0 <= answer_index < len(options):
            raise ValueError(f"invalid options or gold answer for item {item['id']}")
    return items


def load_saved_records(
    path: Path, arm: str, items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    expected = {item["id"]: item for item in items}
    records = []
    seen = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        record = json.loads(line)
        item = expected.get(record.get("id"))
        if (
            item is None
            or record.get("arm") != arm
            or record.get("id") in seen
            or record.get("prompt") != prompt_for(item)
            or record.get("gold") != item["answer"]
        ):
            raise ValueError(
                f"invalid or duplicate saved response at {path}:{line_number}"
            )
        seen.add(record["id"])
        records.append(record)
    return records


def prompt_for(item: dict[str, Any]) -> str:
    options = "\n".join(
        f"{chr(ord('A') + index)}. {option}"
        for index, option in enumerate(item["options"])
    )
    return (
        f"Question: {item['question']}\nOptions:\n{options}\n"
        "Choose the best option. Reply with exactly one capital letter and no explanation."
    )


def grammar_for_option_count(option_count: int) -> str:
    if not 4 <= option_count <= 10:
        raise ValueError("MMLU-Pro option count must be between 4 and 10")
    last = chr(ord("A") + option_count - 1)
    return f"root ::= [A-{last}]"


def prediction_is_available(prediction: str | None, option_count: int) -> bool:
    return prediction is not None and 0 <= ord(prediction) - ord("A") < option_count


def cap_probe_passes(probe: dict[str, Any]) -> bool:
    return probe.get("valid") is True and probe.get("finish_reason") == "stop"


def parse_answer(text: str) -> str | None:
    match = OPTION_RE.fullmatch(text.strip())
    return match.group(1) if match else None


def wilson_interval(correct: int, total: int) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    rate = correct / total
    scale = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / scale
    margin = (
        z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / scale
    )
    return [center - margin, center + margin]


def mcnemar_exact(wins: int, losses: int) -> float:
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (2**discordant))


def bootstrap_difference(
    left: list[bool], right: list[bool], seed: int = 42, samples: int = 20000
) -> list[float]:
    if len(left) != len(right) or not left:
        raise ValueError("paired samples must be non-empty and equal length")
    differences = [int(a) - int(b) for a, b in zip(left, right, strict=True)]
    rng = random.Random(seed)
    n = len(differences)
    draws = sorted(
        sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)
    )
    return [draws[math.floor(0.025 * samples)], draws[math.ceil(0.975 * samples) - 1]]


def read_proc_stat(pid: int) -> tuple[float, int]:
    fields = (
        Path(f"/proc/{pid}/stat").read_text(encoding="ascii").split(") ", 1)[1].split()
    )
    ticks = int(fields[11]) + int(fields[12])
    status = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    peak_kib = next(
        int(line.split()[1])
        for line in status.splitlines()
        if line.startswith("VmHWM:")
    )
    return ticks / os.sysconf("SC_CLK_TCK"), peak_kib


def host_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "captured_utc": datetime.now(UTC).isoformat(),
        "loadavg": Path("/proc/loadavg").read_text().strip(),
        "cpu_frequency_khz": {},
    }
    for cpu in range(6):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
        if path.exists():
            snapshot["cpu_frequency_khz"][str(cpu)] = int(path.read_text().strip())
    for name, command in (
        ("memory", ["free", "-b"]),
        ("sensors", ["sensors"]),
        (
            "gpus",
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu",
                "--format=csv,noheader",
            ],
        ),
    ):
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, check=False, timeout=20
            )
            snapshot[name] = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            snapshot[name] = None
    return snapshot


def http_json(
    url: str, payload: dict[str, Any] | None = None, timeout: int = 30
) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if body is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def request_completion(
    base_url: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str,
    grammar: str,
    timeout_seconds: int = 3600,
) -> tuple[dict[str, Any] | None, float, str | None]:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "reasoning_effort": reasoning_effort,
        "grammar": grammar,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": False,
    }
    started = time.perf_counter()
    try:
        result = http_json(
            f"{base_url}/v1/chat/completions", payload, timeout=timeout_seconds
        )
        return result, time.perf_counter() - started, None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        return None, time.perf_counter() - started, f"{type(error).__name__}: {error}"


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(fraction * len(values)) - 1)]


def arm_configs(root: Path) -> dict[str, tuple[Path, list[str]]]:
    qwen_dir = root / "qwen4-test" / "ISTA-GSQ-RCO-IQ3_XXS"
    qwen_model = qwen_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    adapter = qwen_dir / "Qwen4-35B-A3B-Pi-Agent-v2-LoRA-F16.gguf"
    inkling = Path(
        "/home/mkinney/models/Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    )
    return {
        "qwen4_iq3_xxs_base": (qwen_model, []),
        "qwen4_iq3_xxs_pi_agent_v2": (qwen_model, ["--lora-scaled", f"{adapter}:1.0"]),
        "inkling_iq3_s_base": (inkling, []),
    }


def verify_artifacts(configs: dict[str, tuple[Path, list[str]]]) -> dict[str, str]:
    paths: dict[str, tuple[Path, str]] = {}
    for arm, (model, extra_args) in configs.items():
        expected = ARTIFACT_SHA256[
            "qwen4_iq3_xxs_base" if arm.startswith("qwen4") else arm
        ]
        paths[str(model)] = (model, expected)
        if arm.startswith("qwen4"):
            ngram = model.parent / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            ngram = ngram.resolve(strict=True)
            paths[str(ngram)] = (ngram, ARTIFACT_SHA256["qwen4_iq3_xxs_ngram"])
        if extra_args:
            adapter = Path(extra_args[1].rsplit(":", maxsplit=1)[0])
            paths[str(adapter)] = (adapter, ARTIFACT_SHA256["qwen4_pi_agent_v2"])
    actual: dict[str, str] = {}
    for key, (path, expected) in paths.items():
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError(f"artifact SHA-256 mismatch for {path}: {digest}")
        actual[key] = digest
        print(f"verified artifact {path}", flush=True)
    return actual


def completion_fields(
    result: dict[str, Any] | None,
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    if result is None:
        return "", "", {}, {}
    choice = result.get("choices", [{}])[0]
    message = choice.get("message", {})
    return (
        str(message.get("content") or ""),
        str(message.get("reasoning_content") or ""),
        result.get("usage", {}),
        result.get("timings", {}),
    )


def score_arm(
    records: list[dict[str, Any]], elapsed_seconds: float | None = None
) -> dict[str, Any]:
    total = len(records)
    correct = sum(bool(record["correct"]) for record in records)
    valid = sum(bool(record["valid"]) for record in records)
    latencies = [record["latency_seconds"] for record in records]
    prompt_ms = [
        record["timings"]["prompt_ms"]
        for record in records
        if "prompt_ms" in record["timings"]
    ]
    completion_tokens = sum(
        record["usage"].get("completion_tokens", 0) for record in records
    )
    predicted_ms = sum(record["timings"].get("predicted_ms", 0) for record in records)
    categories: dict[str, dict[str, int]] = {}
    for record in records:
        counts = categories.setdefault(record["category"], {"correct": 0, "total": 0})
        counts["total"] += 1
        counts["correct"] += int(record["correct"])
    for counts in categories.values():
        counts["accuracy"] = counts["correct"] / counts["total"]
    elapsed = elapsed_seconds if elapsed_seconds is not None else sum(latencies)
    return {
        "items": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "wilson_95": wilson_interval(correct, total),
        "valid_answers": valid,
        "valid_answer_rate": valid / total if total else 0.0,
        "invalid_answers": total - valid,
        "category_accuracy": categories,
        "median_latency_seconds": statistics.median(latencies) if latencies else None,
        "p95_latency_seconds": percentile(latencies, 0.95),
        "questions_per_second": total / elapsed if elapsed else 0.0,
        "prompt_tokens": sum(
            record["usage"].get("prompt_tokens", 0) for record in records
        ),
        "completion_tokens": completion_tokens,
        "server_prompt_eval_median_ms": statistics.median(prompt_ms)
        if prompt_ms
        else None,
        "generated_tokens_per_second": completion_tokens / (predicted_ms / 1000)
        if predicted_ms
        else None,
    }


def comparison(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> dict[str, Any]:
    left_by_id = {record["id"]: record for record in left}
    right_by_id = {record["id"]: record for record in right}
    if left_by_id.keys() != right_by_id.keys():
        raise ValueError("paired arms do not contain identical question IDs")
    ids = sorted(left_by_id)
    left_correct = [bool(left_by_id[item]["correct"]) for item in ids]
    right_correct = [bool(right_by_id[item]["correct"]) for item in ids]
    wins = sum(a and not b for a, b in zip(left_correct, right_correct, strict=True))
    losses = sum(b and not a for a, b in zip(left_correct, right_correct, strict=True))
    ties = len(ids) - wins - losses
    return {
        "left_arm": left[0]["arm"] if left else None,
        "right_arm": right[0]["arm"] if right else None,
        "paired_items": len(ids),
        "left_wins": wins,
        "right_wins": losses,
        "ties": ties,
        "mcnemar_exact_two_sided_p": mcnemar_exact(wins, losses),
        "left_minus_right_accuracy": sum(left_correct) / len(ids)
        - sum(right_correct) / len(ids),
        "paired_bootstrap_95": bootstrap_difference(left_correct, right_correct),
    }


def run_arm(
    arm: str,
    model: Path,
    extra_args: list[str],
    server: Path,
    items: list[dict[str, Any]],
    previous_records: list[dict[str, Any]],
    output: Path,
    port: int,
    max_tokens: int,
    context: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arm_dir = output / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_path = arm_dir / "server.log"
    taskset = shutil.which("taskset")
    if taskset is None:
        raise FileNotFoundError(
            "taskset is required to pin the benchmark server to CPUs 0-5"
        )
    command = [
        taskset,
        "-c",
        "0-5",
        str(server),
        "--model",
        str(model),
        *extra_args,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--n-gpu-layers",
        "0",
        "--threads",
        "6",
        "--threads-batch",
        "6",
        "--threads-http",
        "1",
        "--ctx-size",
        str(context),
        "--batch-size",
        "512",
        "--ubatch-size",
        "128",
        "--flash-attn",
        "off",
        "--parallel",
        "1",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
    ]
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    started = time.perf_counter()
    with log_path.open("a" if previous_records else "w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            base_url = f"http://127.0.0.1:{port}"
            health_deadline = time.monotonic() + 900
            while time.monotonic() < health_deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"{arm} server exited during load; see {log_path}"
                    )
                try:
                    http_json(f"{base_url}/health", timeout=5)
                    break
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                    time.sleep(0.5)
            else:
                raise TimeoutError(
                    f"{arm} server did not become healthy; see {log_path}"
                )
            load_seconds = time.perf_counter() - started
            props = http_json(f"{base_url}/props")
            template = props.get("chat_template")
            template_bytes = str(template or "").encode("utf-8")
            (arm_dir / "server_props.json").write_text(
                json.dumps(props, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            warmup, warmup_latency, warmup_error = request_completion(
                base_url,
                PREFLIGHT_PROMPT,
                max_tokens,
                REASONING_EFFORT_BY_ARM[arm],
                grammar_for_option_count(4),
            )
            (arm_dir / "warmup.json").write_text(
                json.dumps(
                    {
                        "response": warmup,
                        "latency_seconds": warmup_latency,
                        "error": warmup_error,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            if warmup_error or warmup is None:
                raise RuntimeError(f"{arm} warm-up request failed: {warmup_error}")
            cpu_start, _ = read_proc_stat(process.pid)
            inference_started = time.perf_counter()
            records = list(previous_records)
            previous_ids = {record["id"] for record in records}
            response_path = arm_dir / "responses.jsonl"
            mode = "a" if previous_records else "w"
            with response_path.open(mode, encoding="utf-8", buffering=1) as responses:
                for index, item in enumerate(items, start=1):
                    if item["id"] in previous_ids:
                        continue
                    prompt = prompt_for(item)
                    result, latency, error = request_completion(
                        base_url,
                        prompt,
                        max_tokens,
                        REASONING_EFFORT_BY_ARM[arm],
                        grammar_for_option_count(len(item["options"])),
                    )
                    final_text, reasoning_text, usage, timings = completion_fields(
                        result
                    )
                    prediction = parse_answer(final_text)
                    valid_prediction = prediction_is_available(
                        prediction, len(item["options"])
                    )
                    record = {
                        "arm": arm,
                        "id": item["id"],
                        "category": item["category"],
                        "prompt": prompt,
                        "gold": item["answer"],
                        "prediction": prediction,
                        "valid": valid_prediction,
                        "correct": valid_prediction and prediction == item["answer"],
                        "raw_final_text": final_text,
                        "raw_reasoning_text": reasoning_text,
                        "usage": usage,
                        "timings": timings,
                        "latency_seconds": latency,
                        "request_error": error,
                        "raw_response": result,
                    }
                    responses.write(
                        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                    records.append(record)
                    if len(records) % 10 == 0:
                        print(f"{arm}: {len(records)}/100 completed", flush=True)
            inference_elapsed = time.perf_counter() - inference_started
            cpu_end, peak_rss_kib = read_proc_stat(process.pid)
            process_cpu_seconds = cpu_end - cpu_start
            run_metadata = {
                "arm": arm,
                "command": command,
                "model_path": str(model),
                "adapter_scale": 1.0 if extra_args else None,
                "server_pid": process.pid,
                "model_load_seconds": load_seconds,
                "scored_wall_seconds": inference_elapsed,
                "total_scored_wall_seconds": inference_elapsed
                + sum(record["latency_seconds"] for record in previous_records),
                "prior_item_count": len(previous_records),
                "resource_metrics_cover_full_arm": not previous_records,
                "server_process_cpu_seconds_scored": process_cpu_seconds,
                "server_cpu_percent_of_one_core": process_cpu_seconds
                / inference_elapsed
                * 100
                if inference_elapsed
                else 0,
                "server_average_percent_of_six_cores": process_cpu_seconds
                / inference_elapsed
                / 6
                * 100
                if inference_elapsed
                else 0,
                "server_peak_rss_kib": peak_rss_kib,
                "chat_template_sha256": hashlib.sha256(template_bytes).hexdigest()
                if template
                else None,
                "chat_template_available_in_props": template is not None,
            }
            (arm_dir / "run_metadata.json").write_text(
                json.dumps(run_metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return records, run_metadata
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = Path(args.dataset)
    server = Path(args.server)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    items = load_items(dataset, args.dataset_sha256)
    configs = arm_configs(Path(args.models_root))
    if not server.is_file():
        raise FileNotFoundError(f"llama-server not found: {server}")
    arm_order = list(ARM_IDS)
    random.Random(42).shuffle(arm_order)
    dataset_sha256 = sha256_file(dataset)
    server_sha256 = sha256_file(server)
    artifact_sha256 = verify_artifacts(configs)
    if args.preflight_all_arms:
        if args.resume or args.probe_id is not None:
            raise ValueError("all-arm preflight uses a fresh output directory")
        if any(output.iterdir()):
            raise FileExistsError("all-arm preflight output directory must be empty")
        results = {}
        for arm in ARM_IDS:
            model, extra_args = configs[arm]
            _, metadata = run_arm(
                arm,
                model,
                extra_args,
                server,
                [],
                [],
                output,
                args.port,
                args.max_tokens,
                args.context,
            )
            warmup_path = output / arm / "warmup.json"
            warmup = json.loads(warmup_path.read_text(encoding="utf-8"))
            response = warmup.get("response") or {}
            choice = response.get("choices", [{}])[0]
            message = choice.get("message", {})
            result = {
                "requested_reasoning_effort": REASONING_EFFORT_BY_ARM[arm],
                "grammar": grammar_for_option_count(4),
                "finish_reason": choice.get("finish_reason"),
                "content_characters": len(message.get("content") or ""),
                "prediction": parse_answer(message.get("content") or ""),
                "reasoning_characters": len(message.get("reasoning_content") or ""),
                "latency_seconds": warmup.get("latency_seconds"),
                "error": warmup.get("error"),
                "resource_metrics": metadata,
            }
            if (
                result["error"]
                or result["finish_reason"] != "stop"
                or not prediction_is_available(result["prediction"], 4)
            ):
                raise RuntimeError(
                    f"{arm} constrained preflight did not return one option letter"
                )
            results[arm] = result
        preflight = {
            "format": "p0-19b-constrained-output-preflight-v1",
            "status": "passed",
            "dataset_sha256": dataset_sha256,
            "server_sha256": server_sha256,
            "artifact_sha256": artifact_sha256,
            "runner_sha256": sha256_file(Path(__file__)),
            "source_revision": SOURCE_REVISION,
            "settings": run_settings(args.max_tokens, args.context),
            "arms": results,
        }
        (output / "preflight_manifest.json").write_text(
            json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(preflight, indent=2, sort_keys=True), flush=True)
        return preflight
    if args.probe_id is not None:
        if args.probe_arm is None:
            raise ValueError("--probe-id requires --probe-arm")
        if args.resume:
            raise ValueError("cap probes use a fresh output directory, not --resume")
        if any(output.iterdir()):
            raise FileExistsError("cap probe output directory must be empty")
        item = next((entry for entry in items if entry["id"] == args.probe_id), None)
        if item is None:
            raise ValueError(f"question ID {args.probe_id} is not in the pinned set")
        model, extra_args = configs[args.probe_arm]
        records, metadata = run_arm(
            args.probe_arm,
            model,
            extra_args,
            server,
            [item],
            [],
            output,
            args.port,
            args.max_tokens,
            args.context,
        )
        record = records[0]
        finish_reason = (
            record.get("raw_response", {}).get("choices", [{}])[0].get("finish_reason")
        )
        probe = {
            "format": "p0-19b-cpu-cap-probe-v4",
            "dataset_sha256": dataset_sha256,
            "server_sha256": server_sha256,
            "artifact_sha256": artifact_sha256,
            "runner_sha256": sha256_file(Path(__file__)),
            "source_revision": SOURCE_REVISION,
            "settings": run_settings(args.max_tokens, args.context),
            "arm": args.probe_arm,
            "question_id": args.probe_id,
            "grammar": grammar_for_option_count(len(item["options"])),
            "valid": record["valid"],
            "correct": record["correct"],
            "finish_reason": finish_reason,
            "usage": record["usage"],
            "latency_seconds": record["latency_seconds"],
            "model_load_seconds": metadata["model_load_seconds"],
            "resource_metrics": metadata,
        }
        probe["status"] = "passed" if cap_probe_passes(probe) else "failed"
        output.mkdir(parents=True, exist_ok=True)
        (output / "probe_manifest.json").write_text(
            json.dumps(probe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(probe, indent=2, sort_keys=True), flush=True)
        if not cap_probe_passes(probe):
            raise RuntimeError(
                "cap probe did not stop with one available option letter"
            )
        return probe
    manifest_path = output / "run_manifest.json"
    previous_manifest: dict[str, Any] = {}
    if args.resume:
        if not manifest_path.is_file():
            raise FileNotFoundError("--resume requires the original run_manifest.json")
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_pins = {
            "format": "p0-19b-cpu-mmlu-pro-run-v1",
            "dataset_sha256": dataset_sha256,
            "server_sha256": server_sha256,
            "artifact_sha256": artifact_sha256,
            "arm_order": arm_order,
            "items": len(items),
            "arm_order_seed": 42,
            "source_revision": SOURCE_REVISION,
            "cpu_affinity": "0-5",
            "cuda_visible_devices": "empty",
            "settings": run_settings(args.max_tokens, args.context),
        }
        validate_resume_manifest(previous_manifest, expected_pins)
    elif not args.resume:
        existing = []
        for arm in ARM_IDS:
            response_path = output / arm / "responses.jsonl"
            if response_path.exists() and response_path.stat().st_size:
                existing.append(response_path)
        if existing:
            raise FileExistsError(
                "output contains responses; pass --resume to continue safely"
            )
    manifest: dict[str, Any] = {
        "format": "p0-19b-cpu-mmlu-pro-run-v1",
        "recorded_utc": datetime.now(UTC).isoformat(),
        "dataset_path": str(dataset),
        "dataset_sha256": dataset_sha256,
        "items": len(items),
        "arm_order_seed": 42,
        "arm_order": arm_order,
        "server_path": str(server),
        "server_sha256": server_sha256,
        "artifact_sha256": artifact_sha256,
        "runner_sha256": sha256_file(Path(__file__)),
        "source_revision": SOURCE_REVISION,
        "cpu_affinity": "0-5",
        "cuda_visible_devices": "empty",
        "settings": run_settings(args.max_tokens, args.context),
        "status": "running",
    }
    if previous_manifest:
        manifest.update(previous_manifest)
        manifest["resume_started_utc"] = datetime.now(UTC).isoformat()
        manifest["runner_sha256"] = sha256_file(Path(__file__))
        manifest["status"] = "running"
    else:
        manifest["host_before"] = host_snapshot()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    all_records: dict[str, list[dict[str, Any]]] = {}
    all_metadata: dict[str, dict[str, Any]] = {}
    for index, arm in enumerate(arm_order):
        model, extra_args = configs[arm]
        if not model.is_file():
            raise FileNotFoundError(f"model file not found for {arm}: {model}")
        response_path = output / arm / "responses.jsonl"
        previous_records = (
            load_saved_records(response_path, arm, items) if args.resume else []
        )
        if len(previous_records) == len(items):
            metadata_path = output / arm / "run_metadata.json"
            metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.exists()
                else {
                    "arm": arm,
                    "resource_metrics_cover_full_arm": False,
                    "total_scored_wall_seconds": sum(
                        record["latency_seconds"] for record in previous_records
                    ),
                }
            )
            metadata.setdefault(
                "total_scored_wall_seconds", metadata.get("scored_wall_seconds")
            )
            if metadata["total_scored_wall_seconds"] is None:
                metadata["total_scored_wall_seconds"] = sum(
                    record["latency_seconds"] for record in previous_records
                )
            print(f"Reusing complete saved arm {arm}", flush=True)
            all_records[arm] = previous_records
            all_metadata[arm] = metadata
            continue
        manifest.setdefault("host_before_each_arm", {})[arm] = host_snapshot()
        print(f"Starting {arm} ({index + 1}/3)", flush=True)
        records, metadata = run_arm(
            arm,
            model,
            extra_args,
            server,
            items,
            previous_records,
            output,
            args.port,
            args.max_tokens,
            args.context,
        )
        all_records[arm] = records
        all_metadata[arm] = metadata
        manifest.setdefault("host_after_each_arm", {})[arm] = host_snapshot()
    scores = {
        arm: score_arm(all_records[arm], all_metadata[arm]["total_scored_wall_seconds"])
        for arm in ARM_IDS
    }
    comparisons = {
        f"{left}_vs_{right}": comparison(all_records[left], all_records[right])
        for left, right in (
            ("qwen4_iq3_xxs_base", "inkling_iq3_s_base"),
            ("qwen4_iq3_xxs_base", "qwen4_iq3_xxs_pi_agent_v2"),
            ("qwen4_iq3_xxs_pi_agent_v2", "inkling_iq3_s_base"),
        )
    }
    manifest["host_after"] = host_snapshot()
    manifest["arms"] = all_metadata
    manifest["status"] = "complete"
    manifest["completed_utc"] = datetime.now(UTC).isoformat()
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "format": "p0-19b-cpu-mmlu-pro-summary-v1",
        "dataset_sha256": manifest["dataset_sha256"],
        "items": len(items),
        "arm_order": arm_order,
        "scores": scores,
        "paired_comparisons": comparisons,
        "limitations": [
            "100-item zero-shot local pilot, not official MMLU-Pro leaderboard protocol",
            "not a broad intelligence, coding, long-context or all-metric comparison",
            "TTFT is not measured because requests are non-streaming",
            "external upstream llama.cpp reference only; no llm.asm model runtime was exercised",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="pinned 100-item JSON dataset")
    parser.add_argument("--server", required=True, help="pinned llama-server binary")
    parser.add_argument("--models-root", default="/data/models")
    parser.add_argument(
        "--output", required=True, help="directory for raw and analyzed evidence"
    )
    parser.add_argument("--dataset-sha256", default=DATASET_SHA256)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="completion token cap; pinned in run and probe manifests",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=8192,
        help="server context size; pinned in manifests",
    )
    parser.add_argument(
        "--resume", action="store_true", help="resume validated saved responses"
    )
    parser.add_argument(
        "--probe-id", type=int, help="run one pinned question as a cap probe"
    )
    parser.add_argument(
        "--probe-arm", choices=ARM_IDS, help="model arm required with --probe-id"
    )
    parser.add_argument(
        "--preflight-all-arms",
        action="store_true",
        help="load each pinned model and verify its pinned zero-effort final output",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        if args.max_tokens < 1:
            raise ValueError("--max-tokens must be positive")
        if args.context < args.max_tokens + 512:
            raise ValueError(
                "--context must exceed --max-tokens by at least 512 tokens"
            )
        if (args.probe_id is None) != (args.probe_arm is None):
            raise ValueError("--probe-id and --probe-arm must be supplied together")
        if args.preflight_all_arms and args.probe_id is not None:
            raise ValueError("all-arm preflight and cap probe are separate runs")
        run(args)
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
        KeyError,
    ) as error:
        print(f"benchmark failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
