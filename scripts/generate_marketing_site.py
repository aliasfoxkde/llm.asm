#!/usr/bin/env python3
"""P7.13: Static marketing/product site generator.

Emits site/index.html, site/docs/index.html, site/downloads/index.html and
site/about/index.html from the repository's own evidence:

- Support labels come from docs/FEATURES.md status vocabulary (Supported /
  Experimental / Planned / Blocked) — the site never invents claims.
- Performance figures are only shown when they come from a published
  benchmark record or a linked evidence document; otherwise the page links
  to the raw data instead of quoting numbers.
- Deterministic: identical inputs produce byte-identical output.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

STYLE = """
body { font-family: system-ui, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; line-height: 1.6; color: #1a1a1a; }
header { border-bottom: 2px solid #333; padding-bottom: 10px; margin-bottom: 20px; }
nav a { margin-right: 16px; }
.hero { padding: 40px 20px; background: #f0f2f8; border-radius: 10px; margin-bottom: 30px; }
.hero h1 { margin: 0 0 10px 0; }
.features { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 30px; }
.feature { padding: 16px; background: #f7f7f7; border-radius: 5px; border-left: 4px solid #667eea; }
.feature h3 { margin-top: 0; }
table { width: 100%; border-collapse: collapse; margin-bottom: 20px; }
th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid #ddd; vertical-align: top; }
th { background: #333; color: white; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 3px; font-size: 12px; font-weight: bold; }
.badge-supported { background: #28a745; color: white; }
.badge-experimental { background: #ffc107; color: black; }
.badge-planned { background: #17a2b8; color: white; }
.badge-blocked { background: #dc3545; color: white; }
.note { background: #fff8e6; border-left: 4px solid #ffc107; padding: 12px 16px; margin: 20px 0; }
footer { margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #666; font-size: 0.9em; }
code, pre { background: #f5f5f5; border-radius: 4px; }
pre { padding: 12px; overflow-x: auto; }
"""

NAV = """<nav>
<a href="../">Home</a>
<a href="../benchmarks/">Benchmarks</a>
<a href="../dashboard/">Dashboard</a>
<a href="./">Docs</a>
<a href="../downloads/">Downloads</a>
<a href="../about/">About</a>
</nav>"""


def _page(title: str, body: str, nav: str = NAV) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<style>{STYLE}</style>
</head>
<body>
<header>
<h1>llm.asm</h1>
<p>High-performance local inference engine — assembly-first, evidence-backed</p>
{nav}
</header>
{body}
<footer>
<p>llm.asm is open source (see <a href="https://github.com/aliasfoxkde/llm.asm">GitHub</a>).
Claims on this site are limited to what is measured and linked in the repository;
see the <a href="../about/">About</a> page for the evidence policy.</p>
</footer>
</body>
</html>
"""


def _parse_features(features_md: Path) -> list[tuple[str, str, str]]:
    """Extract (capability, status, evidence) rows from FEATURES.md."""
    text = features_md.read_text()
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[0] in ("Capability", "---") or set(cells[0]) <= {"-"}:
            continue
        capability, status, evidence = cells[0], cells[1], cells[2]
        if not capability or capability.startswith("["):
            continue
        rows.append((capability, status, evidence))
    return rows


def _status_class(status: str) -> str:
    lowered = status.lower()
    if lowered.startswith("supported"):
        return "supported"
    if lowered.startswith("experimental"):
        return "experimental"
    if lowered.startswith("planned"):
        return "planned"
    if lowered.startswith("blocked"):
        return "blocked"
    return "planned"


def generate_marketing_site(repo_root: Path, output_dir: Path) -> dict:
    features_md = repo_root / "docs" / "FEATURES.md"
    if not features_md.exists():
        raise FileNotFoundError(f"missing evidence source: {features_md}")

    rows = _parse_features(features_md)
    supported = [r for r in rows if r[1].lower().startswith("supported")]
    experimental = [r for r in rows if r[1].lower().startswith("experimental")]
    planned = [r for r in rows if r[1].lower().startswith("planned")]
    blocked = [r for r in rows if r[1].lower().startswith("blocked")]

    def feature_table(items: list[tuple[str, str, str]], limit: int = 8) -> str:
        out = [
            "<table><thead><tr><th>Capability</th><th>Status</th><th>Evidence</th></tr></thead><tbody>"
        ]
        for capability, status, evidence in items[:limit]:
            out.append(
                f"<tr><td>{html.escape(capability)}</td>"
                f'<td><span class="badge badge-{_status_class(status)}">{html.escape(status)}</span></td>'
                f"<td>{html.escape(evidence[:200])}</td></tr>"
            )
        if len(items) > limit:
            out.append(
                f'<tr><td colspan=3><a href="https://github.com/aliasfoxkde/llm.asm/blob/main/docs/FEATURES.md">Full matrix ({len(items)} rows) on GitHub</a></td></tr>'
            )
        out.append("</tbody></table>")
        return "\n".join(out)

    # --- Landing page ---
    landing_body = f"""
<div class="hero">
<h2>Local inference you can verify</h2>
<p>llm.asm runs language models directly on your hardware — CPU assembly kernels,
validated GPU paths, and a public benchmark ecosystem where every number links to
raw data.</p>
</div>

<div class="features">
<div class="feature"><h3>⚡ Assembly-first CPU kernels</h3>
<p>Hand-written x86-64 kernels with runtime ISA dispatch and bitwise parity against
reference implementations.</p></div>
<div class="feature"><h3>📊 Transparent benchmarks</h3>
<p>Versioned public run format, offline validation, privacy-sanitized exports and a
static explorer with cohort separation. <a href="../benchmarks/">Open the explorer</a>.</p></div>
<div class="feature"><h3>🔒 Privacy-first</h3>
<p>Local inference by default. No telemetry, no uploads, no localhost scanning.</p></div>
<div class="feature"><h3>🧪 Honest support labels</h3>
<p>Every capability is labeled Supported / Experimental / Planned / Blocked with
linked evidence. Nothing is claimed without a measurement.</p></div>
</div>

<h2>What is supported today</h2>
{feature_table(supported)}

<div class="note"><strong>Scope note:</strong> this site describes the current
repository state only. Experimental and planned items are listed with their
limits; no browser parity, universal hardware or composite ranking is claimed.</div>

<h2>Quick start</h2>
<pre>git clone https://github.com/aliasfoxkde/llm.asm
cd llm.asm
make cpu-regression   # deterministic CPU checks</pre>
"""
    (output_dir).mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_text(_page("llm.asm — local inference", landing_body, nav=""))

    # --- Docs index ---
    docs_body = """
<h2>Documentation</h2>
<table>
<thead><tr><th>Document</th><th>Purpose</th></tr></thead>
<tbody>
<tr><td><a href="https://github.com/aliasfoxkde/llm.asm/blob/main/README.md">README</a></td><td>Project overview and build entry points</td></tr>
<tr><td><a href="https://github.com/aliasfoxkde/llm.asm/blob/main/docs/FEATURES.md">FEATURES.md</a></td><td>Authoritative support matrix with evidence links</td></tr>
<tr><td><a href="https://github.com/aliasfoxkde/llm.asm/blob/main/docs/ROADMAP.md">ROADMAP.md</a></td><td>Milestone-level priorities and progress log</td></tr>
<tr><td><a href="https://github.com/aliasfoxkde/llm.asm/blob/main/docs/PRACTICES.md">PRACTICES.md</a></td><td>Engineering conventions: correctness, testing, performance</td></tr>
<tr><td><a href="https://github.com/aliasfoxkde/llm.asm/blob/main/docs/benchmarks/README.md">Benchmark protocol</a></td><td>How benchmark runs are measured and reported</td></tr>
<tr><td><a href="https://github.com/aliasfoxkde/llm.asm/blob/main/docs/formats/public-benchmark-run-v1.md">Public run format v1</a></td><td>Versioned schema for public benchmark records</td></tr>
</tbody>
</table>
"""
    docs_dir = output_dir / "docs"
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "index.html").write_text(_page("llm.asm — Documentation", docs_body))

    # --- Downloads page ---
    downloads_body = """
<h2>Downloads</h2>
<p>llm.asm is built from source. There are no prebuilt binaries in this
repository; the deterministic build is the supported distribution channel.</p>
<pre>git clone https://github.com/aliasfoxkde/llm.asm
cd llm.asm
make cpu-regression</pre>
<p>Benchmark data for the public explorer is generated from accepted run
manifests; see the <a href="../benchmarks/">explorer downloads</a>.</p>
"""
    downloads_dir = output_dir / "downloads"
    downloads_dir.mkdir(exist_ok=True)
    (downloads_dir / "index.html").write_text(_page("llm.asm — Downloads", downloads_body))

    # --- About page ---
    about_body = f"""
<h2>About llm.asm</h2>
<p>llm.asm is an open-source local inference engine written around
hand-optimized assembly kernels, with a public benchmark ecosystem built on
versioned, independently validated run records.</p>

<h3>Evidence policy</h3>
<ul>
<li>Performance claims appear only with a linked measurement and raw data.</li>
<li>Support labels follow the repository matrix:
<span class="badge badge-supported">Supported</span>
<span class="badge badge-experimental">Experimental</span>
<span class="badge badge-planned">Planned</span>
<span class="badge badge-blocked">Blocked</span></li>
<li>Upstream llama.cpp reference results are labeled as such and are never
presented as llm.asm results.</li>
</ul>

<h3>Current matrix summary</h3>
<table>
<thead><tr><th>Status</th><th>Count</th></tr></thead>
<tbody>
<tr><td><span class="badge badge-supported">Supported</span></td><td>{len(supported)}</td></tr>
<tr><td><span class="badge badge-experimental">Experimental</span></td><td>{len(experimental)}</td></tr>
<tr><td><span class="badge badge-planned">Planned</span></td><td>{len(planned)}</td></tr>
<tr><td><span class="badge badge-blocked">Blocked</span></td><td>{len(blocked)}</td></tr>
</tbody>
</table>

<h3>Experimental highlights</h3>
{feature_table(experimental, limit=6)}

<h3>License</h3>
<p>See the <a href="https://github.com/aliasfoxkde/llm.asm/blob/main/LICENSE">LICENSE</a>
file in the repository.</p>
"""
    about_dir = output_dir / "about"
    about_dir.mkdir(exist_ok=True)
    (about_dir / "index.html").write_text(_page("llm.asm — About", about_body))

    return {
        "pages": 4,
        "supported": len(supported),
        "experimental": len(experimental),
        "planned": len(planned),
        "blocked": len(blocked),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the marketing/product site (P7.13).")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--output", type=Path, default=None, help="output directory (default: <repo-root>/site)"
    )
    args = parser.parse_args(argv)

    output = args.output or (args.repo_root / "site")
    summary = generate_marketing_site(args.repo_root, output)
    print(
        f"✅ Marketing site generated: {output}\n"
        f"   Pages: {summary['pages']}; matrix rows — supported: {summary['supported']}, "
        f"experimental: {summary['experimental']}, planned: {summary['planned']}, "
        f"blocked: {summary['blocked']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
