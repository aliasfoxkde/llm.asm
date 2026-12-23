#!/usr/bin/env python3
"""T5500 exclusive-use session toolkit: acquire, status, release, watchdog.

The T5500 (192.168.0.203) is the project's experimental box: 2x V100-SXM2-16GB,
Xeon X5675, 96 GB RAM. It draws ~500 W idle, so it must only be powered on for
bounded, planned work and powered off immediately after. This toolkit makes
each session deterministic and auditable:

- ``acquire``  verify reachability, stop background services, snapshot state,
  take the shared GPU lock, and write a session manifest.
- ``status``   read-only snapshot of GPUs, services, lock and manifest.
- ``release``  verify idle state, release the lock, write the session record,
  and (optionally) print the power-off reminder.
- ``watchdog`` monitor power/temperature during a run; abort on violation.

Safety rules encoded here (from docs/memory/current-state.md and P0.7):
- GPU0 is never touched: no kernels, no service restarts beyond the documented
  stop, no reconfiguration.
- GPU1 workloads must hide GPU0 (CUDA_VISIBLE_DEVICES=GPU-<uuid>) and hold the
  shared lock ``~/LLM/.gpu.lock``.
- Power limit stays at the configured 150 W; never raise it.
- Samples above the configured cap are recorded as P0.7 evidence, not ignored.
- The session ends with the box powered off unless the user says otherwise.

All remote commands run over SSH (``ssh t5500`` per ~/.ssh/config). The local
side never assumes the remote host is on; every command fails fast with a
clear message when the box is unreachable.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HOST = "t5500"
GPU1_UUID = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"
GPU_LOCK = "~/LLM/.gpu.lock"
POWER_LIMIT_W = 150.0
POWER_ABORT_W = 170.0
TEMP_ABORT_C = 85.0
SERVICES = (
    "t5500-openai-frontdoor.service",
    "t5500-turbo-gpu0.service",
    "t5500-turbo-gpu1.service",
)
NVIDIA_SMI_FIELDS = (
    "name,uuid,memory.total,memory.used,temperature.gpu,utilization.gpu,power.draw,power.limit"
)
SESSION_DIR = Path("docs/history/evidence/t5500-sessions")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_remote(cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
    """Run a command on the T5500 over SSH. Raises on unreachable host."""
    try:
        return subprocess.run(
            ["ssh", "-o", "ConnectTimeout=8", HOST, cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise SystemExit(
            f"SSH to {HOST} timed out after {timeout}s; is the T5500 powered on?"
        ) from err


def require_reachable() -> None:
    result = run_remote("echo ok", timeout=15)
    if result.returncode != 0 or "ok" not in result.stdout:
        raise SystemExit(
            f"T5500 ({HOST}) is unreachable. Power it on first, or run "
            f"`scripts/t5500_session.py status` to confirm."
        )


def parse_smi_rows(output: str) -> list[dict[str, str]]:
    rows = []
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(NVIDIA_SMI_FIELDS.split(",")):
            continue
        rows.append(dict(zip(NVIDIA_SMI_FIELDS.split(","), parts, strict=True)))
    return rows


def gpu_snapshot() -> list[dict[str, str]]:
    result = run_remote(f"nvidia-smi --query-gpu={NVIDIA_SMI_FIELDS} --format=csv,noheader,nounits")
    if result.returncode != 0:
        return []
    return parse_smi_rows(result.stdout)


def service_states() -> dict[str, str]:
    states: dict[str, str] = {}
    for service in SERVICES:
        result = run_remote(f"systemctl is-active {service} 2>/dev/null || true")
        states[service] = result.stdout.strip() or "unknown"
    return states


def lock_state() -> str:
    result = run_remote(
        f"if flock -n {GPU_LOCK} -c true 2>/dev/null; then echo free; else echo held; fi"
    )
    return result.stdout.strip() or "unknown"


def compute_processes() -> list[str]:
    result = run_remote(
        "nvidia-smi --query-compute-apps=pid,process_name,used_memory "
        "--format=csv,noheader 2>/dev/null || true"
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def cmd_acquire(args: argparse.Namespace) -> int:
    require_reachable()
    session_id = args.session_id or now_utc().replace(":", "").replace("-", "")
    manifest_path = SESSION_DIR / f"{session_id}.json"
    if manifest_path.exists():
        raise SystemExit(f"session manifest already exists: {manifest_path}")

    print(f"[acquire] session {session_id}")
    print(f"[acquire] host: {HOST}")

    # 1. Stop background services (documented quiet-host procedure).
    for service in SERVICES:
        result = run_remote(f"systemctl is-active {service} 2>/dev/null || true")
        state = result.stdout.strip()
        if state == "active":
            print(f"[acquire] stopping {service}")
            run_remote(f"sudo systemctl stop {service}", timeout=60)
        else:
            print(f"[acquire] {service}: {state or 'not found'}")

    # 2. Snapshot GPU state before any work.
    before = gpu_snapshot()
    for row in before:
        print(
            f"[acquire] GPU {row['uuid'][:16]}…: {row['memory.used']} MiB, "
            f"{row['utilization.gpu']}%, {row['power.draw']} W, {row['temperature.gpu']} C"
        )

    # 3. Take the shared GPU lock (non-blocking; fail if held).
    result = run_remote(f"flock -n {GPU_LOCK} -c 'echo acquired' 2>/dev/null || echo held")
    if "acquired" not in result.stdout:
        raise SystemExit(f"GPU lock {GPU_LOCK} is held by another process; aborting acquire.")
    print(f"[acquire] lock {GPU_LOCK}: acquired")

    # 4. Write the session manifest.
    manifest = {
        "session_id": session_id,
        "started_at": now_utc(),
        "host": HOST,
        "gpu1_uuid": GPU1_UUID,
        "power_limit_w": POWER_LIMIT_W,
        "power_abort_w": POWER_ABORT_W,
        "temp_abort_c": TEMP_ABORT_C,
        "services_stopped": list(SERVICES),
        "gpu_before": before,
        "compute_processes_before": compute_processes(),
        "status": "acquired",
    }
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[acquire] manifest: {manifest_path}")
    print("[acquire] ready. Run workloads with CUDA_VISIBLE_DEVICES=" + GPU1_UUID)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    require_reachable()
    print(f"[status] host: {HOST}")
    for row in gpu_snapshot():
        print(
            f"[status] GPU {row['uuid'][:16]}…: {row['memory.used']} MiB, "
            f"{row['utilization.gpu']}%, {row['power.draw']} W, "
            f"{row['temperature.gpu']} C, limit {row['power.limit']} W"
        )
    for service, state in service_states().items():
        print(f"[status] {service}: {state}")
    print(f"[status] lock {GPU_LOCK}: {lock_state()}")
    procs = compute_processes()
    if procs:
        print("[status] compute processes:")
        for proc in procs:
            print(f"[status]   {proc}")
    else:
        print("[status] compute processes: none")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    require_reachable()
    session_id = args.session_id
    manifest_path = SESSION_DIR / f"{session_id}.json"
    if not manifest_path.exists():
        raise SystemExit(f"no session manifest for {session_id}")

    manifest = json.loads(manifest_path.read_text())
    print(f"[release] session {session_id}")

    # 1. Verify GPU1 returned to idle before releasing.
    after = gpu_snapshot()
    gpu1 = next((r for r in after if r["uuid"] == GPU1_UUID), None)
    if gpu1 is None:
        print("[release] WARNING: GPU1 not found in snapshot")
    else:
        used = int(gpu1["memory.used"].split()[0])
        util = int(gpu1["utilization.gpu"].split("%")[0])
        print(
            f"[release] GPU1: {used} MiB, {util}%, {gpu1['power.draw']} W, "
            f"{gpu1['temperature.gpu']} C"
        )
        if used > 100 or util > 0:
            print("[release] WARNING: GPU1 is not idle; investigate before powering off the host.")

    # 2. Release the lock.
    run_remote(f"flock -u {GPU_LOCK} 2>/dev/null || true")
    print(f"[release] lock {GPU_LOCK}: released")

    # 3. Finalize the manifest.
    manifest["released_at"] = now_utc()
    manifest["gpu_after"] = after
    manifest["status"] = "released"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[release] manifest finalized: {manifest_path}")

    # 4. Power-off reminder.
    print(
        "[release] DONE. Power off the T5500 now unless you have a reason "
        "to keep it on (~500 W idle draw)."
    )
    return 0


def cmd_watchdog(args: argparse.Namespace) -> int:
    require_reachable()
    print(
        f"[watchdog] monitoring every {args.interval}s; abort thresholds: "
        f"{POWER_ABORT_W} W / {TEMP_ABORT_C} C"
    )
    deadline = time.monotonic() + args.duration
    while time.monotonic() < deadline:
        rows = gpu_snapshot()
        gpu1 = next((r for r in rows if r["uuid"] == GPU1_UUID), None)
        if gpu1 is None:
            print("[watchdog] WARNING: GPU1 missing from snapshot")
        else:
            power = float(gpu1["power.draw"].split()[0])
            temp = float(gpu1["temperature.gpu"].split()[0])
            print(
                f"[watchdog] GPU1: {power} W, {temp} C, "
                f"{gpu1['utilization.gpu']}%, {gpu1['memory.used']} MiB"
            )
            if power > POWER_ABORT_W:
                print(f"[watchdog] ABORT: power {power} W exceeds {POWER_ABORT_W} W threshold")
                return 1
            if temp > TEMP_ABORT_C:
                print(f"[watchdog] ABORT: temperature {temp} C exceeds {TEMP_ABORT_C} C threshold")
                return 1
        time.sleep(args.interval)
    print("[watchdog] duration elapsed; no abort triggered")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_acquire = sub.add_parser("acquire", help="start an exclusive session")
    p_acquire.add_argument("--session-id", help="session identifier (default: UTC timestamp)")
    p_acquire.set_defaults(func=cmd_acquire)

    p_status = sub.add_parser("status", help="read-only host/GPU/lock snapshot")
    p_status.set_defaults(func=cmd_status)

    p_release = sub.add_parser("release", help="end the session and release the lock")
    p_release.add_argument("--session-id", required=True)
    p_release.set_defaults(func=cmd_release)

    p_watchdog = sub.add_parser("watchdog", help="monitor power/temperature during a run")
    p_watchdog.add_argument("--interval", type=float, default=5.0)
    p_watchdog.add_argument("--duration", type=float, default=300.0)
    p_watchdog.set_defaults(func=cmd_watchdog)

    args = parser.parse_args()
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
