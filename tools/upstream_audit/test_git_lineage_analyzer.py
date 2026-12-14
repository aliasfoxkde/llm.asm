#!/usr/bin/env python3
"""Offline fixture tests for git_lineage_analyzer."""

import json
import subprocess
import tempfile
from pathlib import Path


def test_shared_ancestry():
    """Test analyzer with shared ancestry."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir) / "repo"
        repo.mkdir()

        # Initialize repo
        subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True
        )

        # Create initial commit
        (repo / "file1.txt").write_text("initial")
        subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True
        )

        # Get current branch name
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        default_branch = result.stdout.strip()

        # Create feature branch
        subprocess.run(["git", "branch", "feature"], cwd=repo, check=True, capture_output=True)

        # Add commit to default branch
        (repo / "file2.txt").write_text("main change")
        subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "main change"], cwd=repo, check=True, capture_output=True
        )

        # Add commit to feature
        subprocess.run(["git", "checkout", "feature"], cwd=repo, check=True, capture_output=True)
        (repo / "file3.txt").write_text("feature change")
        subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "feature change"], cwd=repo, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "checkout", default_branch], cwd=repo, check=True, capture_output=True
        )

        # Run analyzer
        result = subprocess.run(
            [
                "python3",
                str(Path(__file__).parent / "git_lineage_analyzer.py"),
                "--repo",
                str(repo),
                "--ref-a",
                default_branch,
                "--ref-b",
                "feature",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        report = json.loads(result.stdout)

        # Verify structure
        assert report["schema_version"] == 1
        assert len(report["comparisons"]) == 1

        comp = report["comparisons"][0]
        assert comp["relationship"] == "divergent"
        assert comp["ahead_of_b"] == 1
        assert comp["behind_b"] == 1
        assert comp["merge_base"] is not None

        print("✓ test_shared_ancestry passed")


def test_path_classification():
    """Test path classification."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from classification import classify_path

    # Test known paths (first match wins)
    assert classify_path("01-qwen3-inference/gpu.asm") == "cpu_engine"
    assert classify_path("00-engine/tools/sass-toolchain/codec.py") == "sass_toolchain"
    assert classify_path("scripts/server.py") == "server_api"
    assert classify_path("docs/README.md") == "build_docs"
    assert classify_path("unknown/path.txt") == "other"

    print("✓ test_path_classification passed")


if __name__ == "__main__":
    test_shared_ancestry()
    test_path_classification()
    print("\nAll tests passed!")
