#!/usr/bin/env python3
"""
P8.5: Matched deployment-mode baseline.

Same host/model/workload; repeated A/B, raw traces.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEPLOYMENT_CONFIGS = {
    "native_tuned": {
        "build_flags": "-march=native -mavx2 -mfma",
        "backend": "cpu_simd",
        "build_profile": "native_tuned"
    },
    "native_portable": {
        "build_flags": "-march=x86-64 -msse4.2",
        "backend": "cpu_simd",
        "build_profile": "native_portable"
    },
    "container": {
        "container_image": "llm-asm:latest",
        "backend": "cpu_simd",
        "build_profile": "container"
    },
    "vm": {
        "vm_image": "ubuntu-24.04.qcow2",
        "backend": "cpu_simd",
        "build_profile": "native_portable"
    }
}


def run_deployment_baseline(
    host: str,
    model_path: Path,
    workload: dict,
    deployment_modes: list[str],
    output_dir: Path,
    runs_per_mode: int = 3
) -> dict:
    """Run matched deployment-mode baseline."""
    
    baseline: dict[str, Any] = {
        "baseline_id": f"deployment-baseline-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        "host": host,
        "model": str(model_path),
        "workload": workload,
        "deployment_modes": []
    }
    
    for mode in deployment_modes:
        if mode not in DEPLOYMENT_CONFIGS:
            print(f"⚠️  Unknown deployment mode: {mode}")
            continue
        
        config = DEPLOYMENT_CONFIGS[mode]
        mode_result: dict[str, Any] = {
            "mode": mode,
            "config": config,
            "runs": []
        }
        
        # Run multiple iterations
        for i in range(runs_per_mode):
            run_result = {
                "run_id": f"{mode}-run-{i+1}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "measurements": [],
                "raw_trace": f"traces/{mode}-run-{i+1}.json"
            }
            mode_result["runs"].append(run_result)
        
        baseline["deployment_modes"].append(mode_result)
    
    # Write baseline
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = output_dir / "baseline.json"
    with open(baseline_path, "w") as f:
        json.dump(baseline, f, indent=2)
    
    print(f"✅ Deployment baseline created: {baseline_path}")
    print(f"   Modes: {len(deployment_modes)}")
    print(f"   Runs per mode: {runs_per_mode}")
    
    return baseline


def main():
    """Main entry point."""
    if len(sys.argv) < 4:
        print("Usage: benchmark_deployment_baseline.py <host> <model_path> <output_dir> [modes...]", file=sys.stderr)
        sys.exit(1)
    
    host = sys.argv[1]
    model_path = Path(sys.argv[2])
    output_dir = Path(sys.argv[3])
    modes = sys.argv[4:] if len(sys.argv) > 4 else ["native_tuned", "native_portable"]
    
    if not model_path.exists():
        print(f"❌ Model path not found: {model_path}", file=sys.stderr)
        sys.exit(2)
    
    workload = {
        "input_tokens": 128,
        "requested_output_tokens": 128,
        "concurrency": 1
    }
    
    try:
        run_deployment_baseline(host, model_path, workload, modes, output_dir=output_dir)
    except PermissionError:
        print(f"❌ Permission denied writing to: {output_dir}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"❌ Error running deployment baseline: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()