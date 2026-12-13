#!/usr/bin/env python3
"""P5.9: Runtime telemetry dashboard generator.

Builds a static dashboard (site/dashboard/index.html) from the repository's
own recorded runtime telemetry:

- First-run calibration artifacts (``calibration.json``) and bounded-search
  results (``search.json``) under ``docs/history/evidence/``.
- Each panel shows only values that were actually measured and recorded, with
  the source artifact path and capture date as provenance.

The dashboard is a *recorded-measurement* view, not a live monitor. It never
presents synthetic or mock metrics as live telemetry; every number links back
to the artifact it came from. Deterministic: identical inputs produce
byte-identical output.
"""

from __future__ import annotations

import argparse
import html
import json
from dataclasses import dataclass, field
from pathlib import Path

STYLE = """
body { font-family: system-ui, sans-serif; max-width: 1100px; margin: 0 auto; padding: 20px; line-height: 1.6; color: #1a1a1a; }
header { border-bottom: 2px solid #333; padding-bottom: 10px; margin-bottom: 20px; }
nav a { margin-right: 16px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-bottom: 24px; }
.card { padding: 16px; background: #f7f7f7; border-radius: 6px; border-left: 4px solid #667eea; }
.card h3 { margin-top: 0; }
table { width: 100%; border-collapse: collapse; margin-bottom: 20px; }
th, td { padding: 6px 10px; text-align: left; border-bottom: 1px solid #ddd; vertical-align: top; }
th { background: #333; color: white; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 3px; font-size: 12px; font-weight: bold; }
.badge-cpu { background: #17a2b8; color: white; }
.badge-gpu { background: #28a745; color: white; }
.note { background: #fff8e6; border-left: 4px solid #ffc107; padding: 12px 16px; margin: 20px 0; }
.prov { color: #666; font-size: 0.85em; }
footer { margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #666; font-size: 0.9em; }
code { background: #f5f5f5; border-radius: 4px; padding: 1px 4px; }
"""

NAV = """<nav>
<a href="../">Home</a>
<a href="../benchmarks/">Benchmarks</a>
<a href="../docs/">Docs</a>
<a href="../downloads/">Downloads</a>
<a href="../about/">About</a>
</nav>"""


@dataclass
class Measurement:
    """One recorded runtime measurement with provenance."""

    source: str
    captured_at: str
    backend: str
    threads: int | None
    prefill_tps: float | None
    decode_tps: float | None
    wall_seconds: float | None
    cpu_percent: float | None
    device: str | None = None
    valid: bool = True


@dataclass
class DashboardData:
    measurements: list[Measurement] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _load_json(path: Path) -> dict | None:
    try:
        loaded: object = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _device_label(candidate: dict) -> str | None:
    preflight = candidate.get("preflight") or {}
    caps = preflight.get("detected_capabilities") or {}
    gpus = caps.get("gpus") or []
    if gpus:
        name = gpus[0].get("name")
        return name if isinstance(name, str) else None
    return None


def parse_calibration(path: Path, repo_root: Path) -> list[Measurement]:
    """Extract per-candidate measurements from a calibration.json artifact."""
    data = _load_json(path)
    if not data:
        return []
    captured = data.get("captured_at_utc", "unknown")
    out: list[Measurement] = []
    for cand in data.get("candidates", []):
        backend = cand.get("backend", "unknown")
        threads = cand.get("threads")
        device = _device_label(cand)
        pre = cand.get("prefill_tokens_per_second") or {}
        dec = cand.get("decode_tokens_per_second") or {}
        runs = cand.get("runs") or []
        walls = [r.get("wall_seconds") for r in runs if r.get("wall_seconds") is not None]
        cpus = [
            r.get("process_cpu_percent") for r in runs if r.get("process_cpu_percent") is not None
        ]
        out.append(
            Measurement(
                source=str(path.relative_to(repo_root)),
                captured_at=captured,
                backend=backend,
                threads=threads,
                prefill_tps=pre.get("median"),
                decode_tps=dec.get("median"),
                wall_seconds=_median(walls) if walls else None,
                cpu_percent=_median(cpus) if cpus else None,
                device=device,
                valid=bool(cand.get("token_sequences_consistent", True)),
            )
        )
    return out


def parse_search(path: Path, repo_root: Path) -> list[Measurement]:
    """Extract per-candidate measurements from a bounded-search search.json."""
    data = _load_json(path)
    if not data:
        return []
    captured = data.get("captured_at_utc", "unknown")
    out: list[Measurement] = []
    for cand in data.get("candidates", []):
        threads = cand.get("threads")
        device = _device_label(cand)
        for m in cand.get("measurements", []):
            if not m.get("valid", True):
                continue
            out.append(
                Measurement(
                    source=str(path.relative_to(repo_root)),
                    captured_at=captured,
                    backend="cuda-volta" if device else "cpu",
                    threads=threads,
                    prefill_tps=m.get("prefill_tokens_per_second"),
                    decode_tps=m.get("decode_tokens_per_second"),
                    wall_seconds=m.get("wall_seconds"),
                    cpu_percent=m.get("process_cpu_percent"),
                    device=device,
                    valid=True,
                )
            )
    return out


def collect_dashboard_data(repo_root: Path) -> DashboardData:
    """Walk evidence artifacts and collect every recorded measurement."""
    evidence = repo_root / "docs" / "history" / "evidence"
    data = DashboardData()
    if not evidence.exists():
        return data
    for path in sorted(evidence.rglob("calibration.json")):
        data.artifacts.append(str(path.relative_to(repo_root)))
        data.measurements.extend(parse_calibration(path, repo_root))
    for path in sorted(evidence.rglob("search.json")):
        data.artifacts.append(str(path.relative_to(repo_root)))
        data.measurements.extend(parse_search(path, repo_root))
    return data


def _backend_class(backend: str) -> str:
    return "gpu" if "cuda" in backend or "gpu" in backend else "cpu"


def _fmt(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{value:.2f}{suffix}"


def render_dashboard(data: DashboardData) -> str:
    cpu = [m for m in data.measurements if _backend_class(m.backend) == "cpu"]
    gpu = [m for m in data.measurements if _backend_class(m.backend) == "gpu"]

    def agg(rows: list[Measurement]) -> str:
        if not rows:
            return "<p>No recorded measurements.</p>"
        pre = [m.prefill_tps for m in rows if m.prefill_tps is not None]
        dec = [m.decode_tps for m in rows if m.decode_tps is not None]
        wall = [m.wall_seconds for m in rows if m.wall_seconds is not None]
        return (
            f"<p>Records: <strong>{len(rows)}</strong> · "
            f"prefill median <strong>{_fmt(_median(pre) if pre else None, ' tok/s')}</strong> · "
            f"decode median <strong>{_fmt(_median(dec) if dec else None, ' tok/s')}</strong> · "
            f"wall median <strong>{_fmt(_median(wall) if wall else None, ' s')}</strong></p>"
        )

    rows_html = []
    for m in data.measurements:
        rows_html.append(
            "<tr>"
            f'<td><span class="badge badge-{_backend_class(m.backend)}">{html.escape(m.backend)}</span></td>'
            f"<td>{html.escape(str(m.threads)) if m.threads is not None else '—'}</td>"
            f"<td>{_fmt(m.prefill_tps, ' tok/s')}</td>"
            f"<td>{_fmt(m.decode_tps, ' tok/s')}</td>"
            f"<td>{_fmt(m.wall_seconds, ' s')}</td>"
            f"<td>{_fmt(m.cpu_percent, '%')}</td>"
            f"<td class='prov'>{html.escape(m.source)}<br>{html.escape(m.captured_at)}</td>"
            "</tr>"
        )

    devices = sorted({m.device for m in data.measurements if m.device})
    device_items = (
        "".join(f"<li>{html.escape(d)}</li>" for d in devices) or "<li>No device recorded.</li>"
    )

    body = f"""
<div class="note">
<strong>Recorded measurements, not live telemetry.</strong> Every figure below was measured and
archived in the repository's evidence tree; it is not a live monitor reading. Each row links to
the artifact it came from.
</div>
<div class="grid">
<div class="card"><h3>CPU backend</h3>{agg(cpu)}</div>
<div class="card"><h3>GPU backend</h3>{agg(gpu)}</div>
<div class="card"><h3>Devices observed</h3><ul>{device_items}</ul></div>
</div>
<h2>Recorded runtime measurements</h2>
<table>
<thead><tr><th>Backend</th><th>Threads</th><th>Prefill</th><th>Decode</th><th>Wall</th><th>CPU %</th><th>Source / captured</th></tr></thead>
<tbody>
{''.join(rows_html)}
</tbody>
</table>
<p class="prov">Artifacts scanned: {len(data.artifacts)}. Sources: first-run calibration and
bounded-search results under <code>docs/history/evidence/</code>.</p>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>llm.asm — Runtime Dashboard</title>
<style>{STYLE}</style>
</head>
<body>
<header>
<h1>llm.asm Runtime Dashboard</h1>
<p>Recorded CPU/GPU telemetry from archived calibration and tuning runs</p>
{NAV}
</header>
{body}
<footer>
<p>Generated deterministically from recorded evidence. No mock metrics are presented as live.
See the <a href="../about/">About</a> page for the evidence policy.</p>
</footer>
</body>
</html>
"""


def generate_runtime_dashboard(repo_root: Path, output_dir: Path) -> dict:
    data = collect_dashboard_data(repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "index.html"
    out_path.write_text(render_dashboard(data))
    return {
        "measurements": len(data.measurements),
        "artifacts": len(data.artifacts),
        "output": str(out_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the recorded-telemetry runtime dashboard."
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--output", type=Path, default=None, help="Output directory (default: site/dashboard)"
    )
    args = parser.parse_args()
    output = args.output or (args.repo_root / "site" / "dashboard")
    summary = generate_runtime_dashboard(args.repo_root, output)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
