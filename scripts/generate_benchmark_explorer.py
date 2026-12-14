#!/usr/bin/env python3
"""P7.10: Static benchmark explorer generator.

Reads a dataset produced by generate_benchmark_dataset.py and emits a static
site under site/benchmarks/:

- index.html: filters (model, hardware, backend, deployment, workload,
  context, trust), cohort table with definitions/sample counts/provisional
  marks, per-cohort distributions (p50/p90/p95/p99, IQR), run table,
  downloadable data links.
- runs/<run-id>/index.html: full manifest, raw trace link, reproduction
  steps, trust labels and timestamps, validation status.
- data/dataset.json + data/index.json: copied dataset for download.

Cohorts group records by comparable dimensions (model id+revision+quant,
backend, deployment mode, workload shape). Incompatible cohorts are never
merged. Cohorts with fewer than 3 runs are marked provisional.

Deterministic: identical input produces byte-identical output.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

RUN_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")

PROVISIONAL_MIN_RUNS = 3
DISTRIBUTION_METRIC = "tokens_per_second"


def _percentile(sorted_values: list[float], p: float) -> float:
    """Linear-interpolation percentile on a sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = k - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def _iqr(sorted_values: list[float]) -> float:
    if len(sorted_values) < 2:
        return 0.0
    q1 = _percentile(sorted_values, 25)
    q3 = _percentile(sorted_values, 75)
    return q3 - q1


def cohort_key(record: dict) -> tuple:
    """Comparable-dimension key. Records with different keys never merge."""
    m = record["manifest"]
    model = m.get("model", {})
    deployment = m.get("deployment", {})
    workload = m.get("workload", {})
    return (
        model.get("id", "?"),
        model.get("revision", "?"),
        model.get("quantization", "?"),
        deployment.get("backend", "?"),
        deployment.get("mode", "?"),
        workload.get("input_tokens", 0),
        workload.get("requested_output_tokens", 0),
        workload.get("concurrency", 1),
    )


def cohort_label(key: tuple) -> str:
    return " / ".join(str(part) for part in key)


def build_cohorts(records: list[dict]) -> list[dict]:
    """Group records into cohorts and compute per-cohort statistics."""
    groups: dict[tuple, list[dict]] = {}
    for record in records:
        groups.setdefault(cohort_key(record), []).append(record)

    cohorts = []
    for key in sorted(groups):
        members = groups[key]
        values = []
        for record in members:
            for measurement in record["manifest"].get("measurements", []):
                if measurement.get("metric") == DISTRIBUTION_METRIC:
                    values.append(float(measurement.get("value", 0.0)))
        values.sort()
        run_samples = sum(
            int(record["manifest"].get("workload", {}).get("repetitions", 1)) for record in members
        )
        cohorts.append(
            {
                "key": list(key),
                "label": cohort_label(key),
                "run_count": len(members),
                "run_samples": run_samples,
                "provisional": len(members) < PROVISIONAL_MIN_RUNS,
                "run_ids": [record["run_id"] for record in members],
                "distribution": {
                    "metric": DISTRIBUTION_METRIC,
                    "n": len(values),
                    "p50": round(_percentile(values, 50), 3),
                    "p90": round(_percentile(values, 90), 3),
                    "p95": round(_percentile(values, 95), 3),
                    "p99": round(_percentile(values, 99), 3),
                    "iqr": round(_iqr(values), 3),
                    "min": round(values[0], 3) if values else 0.0,
                    "max": round(values[-1], 3) if values else 0.0,
                },
            }
        )
    return cohorts


def _filter_options(records: list[dict]) -> dict:
    """Distinct values for each filter dimension."""

    def collect(getter) -> list[str]:
        return sorted({getter(record) for record in records if getter(record)})

    return {
        "model": collect(lambda r: r["manifest"].get("model", {}).get("id", "")),
        "quantization": collect(lambda r: r["manifest"].get("model", {}).get("quantization", "")),
        "cpu_vendor": collect(
            lambda r: r["manifest"].get("hardware", {}).get("cpu", {}).get("vendor", "")
        ),
        "backend": collect(lambda r: r["manifest"].get("deployment", {}).get("backend", "")),
        "deployment": collect(lambda r: r["manifest"].get("deployment", {}).get("mode", "")),
        "trust": collect(lambda r: r.get("trust_label", "")),
    }


def _run_row(record: dict) -> dict:
    m = record["manifest"]
    measurements = {
        measurement.get("metric"): measurement.get("value")
        for measurement in m.get("measurements", [])
    }
    return {
        "run_id": record["run_id"],
        "model": m.get("model", {}).get("id", "?"),
        "quantization": m.get("model", {}).get("quantization", "?"),
        "cpu": m.get("hardware", {}).get("cpu", {}).get("model", "?"),
        "backend": m.get("deployment", {}).get("backend", "?"),
        "deployment": m.get("deployment", {}).get("mode", "?"),
        "input_tokens": m.get("workload", {}).get("input_tokens", 0),
        "output_tokens": m.get("workload", {}).get("requested_output_tokens", 0),
        "concurrency": m.get("workload", {}).get("concurrency", 1),
        "trust": record.get("trust_label", "submitted"),
        "created_at": m.get("created_at", ""),
        "tokens_per_second": measurements.get("tokens_per_second"),
        "prefill_time_ms": measurements.get("prefill_time_ms"),
    }


INDEX_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>llm.asm Benchmark Explorer</title>
<style>
body { font-family: system-ui, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; line-height: 1.5; }
header { border-bottom: 2px solid #333; padding-bottom: 10px; margin-bottom: 20px; }
.filters { background: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 20px; }
.filters label { margin-right: 14px; white-space: nowrap; }
table { width: 100%; border-collapse: collapse; margin-bottom: 30px; }
th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid #ddd; }
th { background: #333; color: white; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 3px; font-size: 12px; }
.badge-protocol-valid { background: #28a745; color: white; }
.badge-reproduced { background: #007bff; color: white; }
.badge-attested { background: #6f42c1; color: white; }
.badge-submitted { background: #ffc107; color: black; }
.provisional { color: #b35c00; font-weight: bold; }
.downloads a { margin-right: 16px; }
h2 { margin-top: 30px; }
</style>
</head>
<body>
<header>
<h1>llm.asm Benchmark Explorer</h1>
<p>Public benchmark dataset. Cohorts group only comparable runs; cohorts with fewer than __PROVISIONAL_MIN__ runs are provisional.</p>
</header>

<div class="filters">
<label>Model <select id="f-model"><option value="">All</option></select></label>
<label>Quantization <select id="f-quant"><option value="">All</option></select></label>
<label>CPU vendor <select id="f-cpu"><option value="">All</option></select></label>
<label>Backend <select id="f-backend"><option value="">All</option></select></label>
<label>Deployment <select id="f-deploy"><option value="">All</option></select></label>
<label>Trust <select id="f-trust"><option value="">All</option></select></label>
<label>Max input tokens <input type="number" id="f-input" min="0" placeholder="any"></label>
<label>Min concurrency <input type="number" id="f-conc" min="1" placeholder="any"></label>
</div>

<h2>Cohorts</h2>
<table id="cohorts-table">
<thead><tr><th>Cohort definition</th><th>Runs</th><th>Samples</th><th>Status</th><th>__METRIC__ p50</th><th>p90</th><th>p95</th><th>p99</th><th>IQR</th></tr></thead>
<tbody id="cohorts-tbody"></tbody>
</table>

<h2>Runs</h2>
<table id="runs-table">
<thead><tr><th>Run</th><th>Model</th><th>CPU</th><th>Backend</th><th>Deployment</th><th>Workload</th><th>Trust</th><th>__METRIC__</th><th>Date</th></tr></thead>
<tbody id="runs-tbody"></tbody>
</table>

<h2>Downloads</h2>
<p class="downloads">
<a href="data/dataset.json">Full dataset (JSON)</a>
<a href="data/index.json">Dataset index</a>
<a href="#" id="download-filtered">Filtered subset (JSON)</a>
</p>

<script id="explorer-data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('explorer-data').textContent);
const FILTER_IDS = {model:'f-model', quantization:'f-quant', cpu_vendor:'f-cpu', backend:'f-backend', deployment:'f-deploy', trust:'f-trust'};

function fillFilters() {
  for (const [dim, id] of Object.entries(FILTER_IDS)) {
    const sel = document.getElementById(id);
    for (const value of DATA.filter_options[dim] || []) {
      const opt = document.createElement('option');
      opt.value = value; opt.textContent = value;
      sel.appendChild(opt);
    }
    sel.addEventListener('change', render);
  }
  document.getElementById('f-input').addEventListener('input', render);
  document.getElementById('f-conc').addEventListener('input', render);
}

function activeFilters() {
  const f = {};
  for (const [dim, id] of Object.entries(FILTER_IDS)) f[dim] = document.getElementById(id).value;
  f.input = document.getElementById('f-input').value;
  f.conc = document.getElementById('f-conc').value;
  return f;
}

function matches(record, f) {
  const m = record.manifest;
  if (f.model && m.model.id !== f.model) return false;
  if (f.quantization && m.model.quantization !== f.quantization) return false;
  if (f.cpu_vendor && m.hardware.cpu.vendor !== f.cpu_vendor) return false;
  if (f.backend && m.deployment.backend !== f.backend) return false;
  if (f.deployment && m.deployment.mode !== f.deployment) return false;
  if (f.trust && record.trust_label !== f.trust) return false;
  if (f.input && m.workload.input_tokens > Number(f.input)) return false;
  if (f.conc && m.workload.concurrency < Number(f.conc)) return false;
  return true;
}

function render() {
  const f = activeFilters();
  const rows = DATA.rows.filter(r => matches(r, f));
  const tbody = document.getElementById('runs-tbody');
  tbody.innerHTML = '';
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="9">No runs match the current filters.</td></tr>';
  }
  for (const r of rows) {
    const tr = tbody.insertRow();
    tr.innerHTML =
      '<td><a href="runs/' + r.run_id + '/">' + r.run_id.slice(0, 12) + '…</a></td>' +
      '<td>' + esc(r.model) + ' ' + esc(r.quantization) + '</td>' +
      '<td>' + esc(r.cpu) + '</td>' +
      '<td>' + esc(r.backend) + '</td>' +
      '<td>' + esc(r.deployment) + '</td>' +
      '<td>' + r.input_tokens + '→' + r.output_tokens + ' @' + r.concurrency + '</td>' +
      '<td><span class="badge badge-' + esc(r.trust) + '">' + esc(r.trust) + '</span></td>' +
      '<td>' + (r.tokens_per_second ?? '—') + '</td>' +
      '<td>' + esc(r.created_at) + '</td>';
  }
  const ctbody = document.getElementById('cohorts-tbody');
  ctbody.innerHTML = '';
  const visibleRuns = new Set(rows.map(r => r.run_id));
  for (const c of DATA.cohorts) {
    const visible = c.run_ids.filter(id => visibleRuns.has(id)).length;
    if (!visible) continue;
    const tr = ctbody.insertRow();
    tr.innerHTML =
      '<td>' + esc(c.label) + '</td>' +
      '<td>' + visible + ' / ' + c.run_count + '</td>' +
      '<td>' + c.run_samples + '</td>' +
      '<td>' + (c.provisional ? '<span class="provisional">provisional</span>' : 'stable') + '</td>' +
      '<td>' + c.distribution.p50 + '</td><td>' + c.distribution.p90 + '</td>' +
      '<td>' + c.distribution.p95 + '</td><td>' + c.distribution.p99 + '</td>' +
      '<td>' + c.distribution.iqr + '</td>';
  }
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

document.getElementById('download-filtered').addEventListener('click', e => {
  e.preventDefault();
  const f = activeFilters();
  const subset = DATA.rows.filter(r => matches(r, f));
  const blob = new Blob([JSON.stringify({filtered: true, record_count: subset.length, run_ids: subset.map(r => r.run_id)}, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'filtered-subset.json';
  a.click();
  URL.revokeObjectURL(a.href);
});

fillFilters();
render();
</script>
</body>
</html>
"""

RUN_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Run __RUN_ID__ — llm.asm Benchmark Explorer</title>
<style>
body { font-family: system-ui, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; line-height: 1.5; }
header { border-bottom: 2px solid #333; padding-bottom: 10px; margin-bottom: 20px; }
pre { background: #f5f5f5; padding: 15px; border-radius: 5px; overflow-x: auto; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 3px; font-size: 12px; }
.badge-protocol-valid { background: #28a745; color: white; }
.badge-reproduced { background: #007bff; color: white; }
.badge-attested { background: #6f42c1; color: white; }
.badge-submitted { background: #ffc107; color: black; }
table { width: 100%; border-collapse: collapse; margin-bottom: 20px; }
th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid #ddd; }
th { background: #333; color: white; }
</style>
</head>
<body>
<header>
<h1>Run __RUN_ID_SHORT__…</h1>
<p><a href="../../">← Back to explorer</a></p>
</header>

<h2>Summary</h2>
<table>
<tr><th>Trust label</th><td><span class="badge badge-__TRUST__">__TRUST__</span> (since __TRUST_TS__)</td></tr>
<tr><th>Validation</th><td>__VALIDATION__</td></tr>
<tr><th>Created</th><td>__CREATED__</td></tr>
<tr><th>Model</th><td>__MODEL__ __QUANT__ (sha256 __MODEL_SHA__)</td></tr>
<tr><th>Hardware</th><td>__CPU__ (__ISA__), __MEM__ GiB RAM</td></tr>
<tr><th>Deployment</th><td>__MODE__ / __BACKEND__</td></tr>
<tr><th>Workload</th><td>__INPUT__ input → __OUTPUT__ requested tokens, concurrency __CONC__, __WARMUPS__ warmups, __REPS__ repetitions</td></tr>
</table>

<h2>Measurements</h2>
<table>
<thead><tr><th>Metric</th><th>Statistic</th><th>Value</th><th>Unit</th></tr></thead>
<tbody>__MEASUREMENT_ROWS__</tbody>
</table>

<h2>Reproduction</h2>
<p>Reproduce with the recorded runtime commit and build profile:</p>
<pre>git checkout __COMMIT__
make __BUILD_PROFILE__
python3 scripts/emit_benchmark_manifest.py --suite __SUITE__ --run-id __RUN_ID__
python3 scripts/validate_benchmark_manifest.py &lt;manifest&gt;</pre>

<h2>Raw data</h2>
<ul>
<li><a href="../../data/dataset.json">Full dataset</a></li>
<li>Source artifact: <code>__SOURCE__</code></li>
<li>Raw trace: see source artifact directory (not published; privacy-sanitized exports only)</li>
</ul>

<h2>Full manifest</h2>
<pre>__MANIFEST_JSON__</pre>
</body>
</html>
"""


def _render_run_page(record: dict, dataset: dict) -> str:
    m = record["manifest"]
    measurement_rows = "\n".join(
        "<tr><td>{metric}</td><td>{statistic}</td><td>{value}</td><td>{unit}</td></tr>".format(
            metric=html.escape(str(measurement.get("metric", ""))),
            statistic=html.escape(str(measurement.get("statistic", ""))),
            value=html.escape(str(measurement.get("value", ""))),
            unit=html.escape(str(measurement.get("unit", ""))),
        )
        for measurement in m.get("measurements", [])
    )
    validation = record.get("validation_status", "unknown")
    replacements = {
        "__RUN_ID__": html.escape(record["run_id"]),
        "__RUN_ID_SHORT__": html.escape(record["run_id"][:16]),
        "__TRUST__": html.escape(record.get("trust_label", "submitted")),
        "__TRUST_TS__": html.escape(str(record.get("trust_label_timestamp", ""))),
        "__VALIDATION__": html.escape(validation),
        "__CREATED__": html.escape(str(m.get("created_at", ""))),
        "__MODEL__": html.escape(str(m.get("model", {}).get("id", ""))),
        "__QUANT__": html.escape(str(m.get("model", {}).get("quantization", ""))),
        "__MODEL_SHA__": html.escape(str(m.get("model", {}).get("sha256", ""))[:16]),
        "__CPU__": html.escape(str(m.get("hardware", {}).get("cpu", {}).get("model", ""))),
        "__ISA__": html.escape(str(m.get("hardware", {}).get("cpu", {}).get("isa", ""))),
        "__MEM__": html.escape(str(m.get("hardware", {}).get("memory_gib", ""))),
        "__MODE__": html.escape(str(m.get("deployment", {}).get("mode", ""))),
        "__BACKEND__": html.escape(str(m.get("deployment", {}).get("backend", ""))),
        "__INPUT__": html.escape(str(m.get("workload", {}).get("input_tokens", ""))),
        "__OUTPUT__": html.escape(str(m.get("workload", {}).get("requested_output_tokens", ""))),
        "__CONC__": html.escape(str(m.get("workload", {}).get("concurrency", ""))),
        "__WARMUPS__": html.escape(str(m.get("workload", {}).get("warmups", ""))),
        "__REPS__": html.escape(str(m.get("workload", {}).get("repetitions", ""))),
        "__MEASUREMENT_ROWS__": measurement_rows,
        "__COMMIT__": html.escape(str(m.get("runtime", {}).get("commit", ""))),
        "__BUILD_PROFILE__": html.escape(str(m.get("runtime", {}).get("build_profile", ""))),
        "__SUITE__": html.escape(str(m.get("suite", {}).get("id", ""))),
        "__SOURCE__": html.escape(record.get("source_artifact", "")),
        "__MANIFEST_JSON__": html.escape(json.dumps(m, indent=2, sort_keys=True)),
    }
    page = RUN_TEMPLATE
    for token, value in replacements.items():
        page = page.replace(token, value)
    return page


def generate_explorer(dataset_path: Path, output_dir: Path) -> dict:
    """Generate the static explorer site. Returns a summary dict."""
    dataset = json.loads(dataset_path.read_text())
    records = dataset.get("records", [])
    for record in records:
        run_id = record.get("run_id", "")
        if not RUN_ID_RE.match(run_id):
            print(f"❌ Invalid run_id in dataset: {run_id!r}", file=sys.stderr)
            sys.exit(2)

    cohorts = build_cohorts(records)
    rows = [_run_row(record) for record in records]
    filter_options = _filter_options(records)

    payload = {
        "dataset_version": dataset.get("dataset_version", ""),
        "record_count": len(records),
        "cohorts": cohorts,
        "rows": rows,
        "filter_options": filter_options,
    }
    # Deterministic embedding: sorted keys, compact separators.
    data_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    # Escape HTML-significant characters so the payload can never break out
    # of the surrounding <script> element regardless of record content.
    data_json = data_json.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

    index_html = INDEX_TEMPLATE.replace("__DATA__", data_json)
    index_html = index_html.replace("__PROVISIONAL_MIN__", str(PROVISIONAL_MIN_RUNS))
    index_html = index_html.replace("__METRIC__", DISTRIBUTION_METRIC)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_text(index_html)

    data_dir = output_dir / "data"
    data_dir.mkdir(exist_ok=True)
    (data_dir / "dataset.json").write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    index_path = dataset_path.parent / "index.json"
    if index_path.exists():
        (data_dir / "index.json").write_text(index_path.read_text())
    else:
        (data_dir / "index.json").write_text(
            json.dumps(
                {
                    "dataset_version": dataset.get("dataset_version", ""),
                    "record_count": len(records),
                    "run_ids": [record["run_id"] for record in records],
                },
                indent=2,
            )
            + "\n"
        )

    runs_dir = output_dir / "runs"
    for record in records:
        run_dir = runs_dir / record["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "index.html").write_text(_render_run_page(record, dataset))

    return {
        "records": len(records),
        "cohorts": len(cohorts),
        "provisional_cohorts": sum(1 for c in cohorts if c["provisional"]),
        "run_pages": len(records),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the static benchmark explorer site (P7.10)."
    )
    parser.add_argument(
        "dataset", type=Path, help="dataset.json from generate_benchmark_dataset.py"
    )
    parser.add_argument("output", type=Path, help="output directory (e.g. site/benchmarks)")
    args = parser.parse_args(argv)

    if not args.dataset.exists():
        print(f"error: dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    summary = generate_explorer(args.dataset, args.output)
    print(
        f"✅ Explorer generated: {args.output}\n"
        f"   Records: {summary['records']}, cohorts: {summary['cohorts']} "
        f"({summary['provisional_cohorts']} provisional), run pages: {summary['run_pages']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
