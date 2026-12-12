from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from check_docs import check


class DocumentationCheckerTests(unittest.TestCase):
    def make_repo(self, link: str) -> Path:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "docs/tasks").mkdir(parents=True)
        (root / "docs/tasks/README.md").write_text("task index\n", encoding="utf-8")
        (root / "docs/tasks/phase-0-example.md").write_text(
            "- [ ] **P0.1 — Example.**\n", encoding="utf-8"
        )
        (root / "docs/README.md").write_text(f"[target]({link})\n", encoding="utf-8")
        (root / "docs/TASKS.md").write_text("[phase](tasks/phase-0-example.md)\n", encoding="utf-8")
        (root / "docs/target.md").write_text("target\n", encoding="utf-8")
        return root

    def test_valid_relative_link_and_task_index_pass(self) -> None:
        self.assertEqual(check(self.make_repo("target.md")), [])

    def test_broken_relative_link_is_reported(self) -> None:
        errors = check(self.make_repo("missing.md"))
        self.assertTrue(any("broken link" in error for error in errors), errors)

    def test_duplicate_task_id_is_reported(self) -> None:
        root = self.make_repo("target.md")
        (root / "docs/tasks/phase-1-example.md").write_text(
            "- [ ] **P0.1 — Duplicate.**\n", encoding="utf-8"
        )
        with (root / "docs/TASKS.md").open("a", encoding="utf-8") as index:
            index.write("[other phase](tasks/phase-1-example.md)\n")
        errors = check(root)
        self.assertTrue(any("duplicate task ID P0.1" in error for error in errors), errors)

    def test_duplicate_numbered_subtask_id_is_reported(self) -> None:
        root = self.make_repo("target.md")
        (root / "docs/tasks/phase-1-example.md").write_text(
            "- [ ] **P1.5b1 — Duplicate child.**\n", encoding="utf-8"
        )
        (root / "docs/tasks/phase-2-example.md").write_text(
            "- [ ] **P1.5b1 — Duplicate child.**\n", encoding="utf-8"
        )
        with (root / "docs/TASKS.md").open("a", encoding="utf-8") as index:
            index.write("[phase 1](tasks/phase-1-example.md)\n")
            index.write("[phase 2](tasks/phase-2-example.md)\n")
        errors = check(root)
        self.assertTrue(any("duplicate task ID P1.5b1" in error for error in errors), errors)

    def test_unindexed_task_file_is_reported(self) -> None:
        root = self.make_repo("target.md")
        (root / "docs/tasks/phase-1-example.md").write_text("- [ ] **P1.2 — Example.**\n")
        errors = check(root)
        self.assertTrue(any("task list missing" in error for error in errors), errors)

    def test_missing_folder_readme_is_reported(self) -> None:
        root = self.make_repo("target.md")
        (root / "docs/research").mkdir()
        errors = check(root)
        self.assertTrue(
            any("missing folder index: docs/research/README.md" in error for error in errors),
            errors,
        )


if __name__ == "__main__":
    unittest.main()
