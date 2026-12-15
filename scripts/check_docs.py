#!/usr/bin/env python3
"""Check documentation links, folder indexes, and task-list navigation."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"!?\[[^\]]*\]\((<[^>]+>|[^)\s]+)(?:\s+[^)]*)?\)")
TASK_ID_RE = re.compile(r"\*\*([A-Z]+(?:\d+)?\.\d+(?:[a-z]\d*)?)\s+—")


def local_target(markdown_file: Path, raw_target: str) -> Path | None:
    target = raw_target[1:-1] if raw_target.startswith("<") else raw_target
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    path = Path(unquote(parsed.path))
    if path.is_absolute():
        return None
    return (markdown_file.parent / path).resolve()


def check(root: Path) -> list[str]:
    errors: list[str] = []
    docs = root / "docs"
    markdown_files = sorted(docs.rglob("*.md"))

    for directory in sorted(path for path in docs.iterdir() if path.is_dir()):
        if not (directory / "README.md").is_file():
            errors.append(f"missing folder index: {directory.relative_to(root)}/README.md")

    for markdown_file in markdown_files:
        source = markdown_file.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(source):
            target = local_target(markdown_file, match.group(1))
            if target is not None and not target.exists():
                relative = target.relative_to(root) if target.is_relative_to(root) else target
                errors.append(f"broken link: {markdown_file.relative_to(root)} -> {relative}")

    task_dir = docs / "tasks"
    task_files = sorted(
        path
        for path in task_dir.glob("*.md")
        if path.name.startswith("phase-") or path.name == "documentation-ai-governance.md"
    )
    identifiers: dict[str, Path] = {}
    for task_file in task_files:
        source = task_file.read_text(encoding="utf-8")
        for task_id in TASK_ID_RE.findall(source):
            if task_id in identifiers:
                errors.append(
                    f"duplicate task ID {task_id}: {identifiers[task_id].relative_to(root)} "
                    f"and {task_file.relative_to(root)}"
                )
            else:
                identifiers[task_id] = task_file

    index = (docs / "TASKS.md").read_text(encoding="utf-8")
    for task_file in task_files:
        relative = task_file.relative_to(docs).as_posix()  # type: ignore[assignment]
        if relative not in index:  # type: ignore[operator]
            errors.append(f"task list missing from docs/TASKS.md: {relative}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args()
    errors = check(args.root.resolve())
    if errors:
        print("Documentation checks failed:")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print("Documentation checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
