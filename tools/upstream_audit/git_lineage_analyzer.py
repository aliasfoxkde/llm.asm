#!/usr/bin/env python3
"""Read-only Git lineage and drift analyzer."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from classification import classify_path

ANALYZER_VERSION = "0.1.0"
SCHEMA_VERSION = 1

def run_git(repo_path, *args, check=True):
    """Run git command safely without shell interpolation."""
    cmd = ["git", "-C", str(repo_path)] + list(args)
    result = subprocess.run(cmd, capture_output=True, text=True, check=check)
    return result.stdout.strip()

def resolve_ref(repo_path, ref):
    """Resolve a ref to its full SHA."""
    try:
        return run_git(repo_path, "rev-parse", ref)
    except subprocess.CalledProcessError:
        return None

def get_merge_base(repo_path, ref_a, ref_b):
    """Get merge base between two refs."""
    try:
        return run_git(repo_path, "merge-base", ref_a, ref_b)
    except subprocess.CalledProcessError:
        return None

def count_ahead_behind(repo_path, ref_a, ref_b, merge_base):
    """Count commits ahead/behind."""
    if not merge_base:
        return None, None
    try:
        ahead = int(run_git(repo_path, "rev-list", "--count", f"{merge_base}..{ref_a}"))
        behind = int(run_git(repo_path, "rev-list", "--count", f"{merge_base}..{ref_b}"))
        return ahead, behind
    except (subprocess.CalledProcessError, ValueError):
        return None, None

def get_changed_paths(repo_path, ref_a, ref_b, merge_base):
    """Get changed paths between refs."""
    if not merge_base:
        return []
    try:
        output = run_git(repo_path, "diff", "--name-status", merge_base, ref_b)
        paths = []
        for line in output.split('\n'):
            if not line.strip():
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            change_type = parts[0][0]
            path = parts[1]
            old_path = parts[2] if len(parts) > 2 and change_type == 'R' else None
            
            type_map = {'A': 'added', 'M': 'modified', 'D': 'deleted', 'R': 'renamed'}
            paths.append({
                "path": path,
                "change_type": type_map.get(change_type, 'modified'),
                "old_path": old_path,
                "classification": classify_path(path)
            })
        return sorted(paths, key=lambda x: x["path"])
    except subprocess.CalledProcessError:
        return []

def get_commit_subjects(repo_path, ref_a, ref_b, merge_base, limit=100):
    """Get commit subjects between refs."""
    if not merge_base:
        return []
    try:
        output = run_git(repo_path, "log", "--format=%s", f"{merge_base}..{ref_b}", "-n", str(limit))
        return output.split('\n') if output else []
    except subprocess.CalledProcessError:
        return []

def determine_relationship(merge_base, ahead, behind):
    """Determine history relationship."""
    if not merge_base:
        return "unrelated"
    if ahead == 0 and behind == 0:
        return "identical"
    if ahead == 0:
        return "ancestral"  # ref_a is ancestor of ref_b
    if behind == 0:
        return "ancestral"  # ref_b is ancestor of ref_a
    return "divergent"

def analyze_comparison(repo_path, ref_a, ref_b):
    """Analyze relationship between two refs."""
    sha_a = resolve_ref(repo_path, ref_a)
    sha_b = resolve_ref(repo_path, ref_b)
    
    if not sha_a or not sha_b:
        return {
            "ref_a": ref_a,
            "ref_b": ref_b,
            "ref_a_sha": sha_a,
            "ref_b_sha": sha_b,
            "relationship": "unrelated",
            "merge_base": None,
            "ahead_of_b": None,
            "behind_b": None,
            "changed_paths": [],
            "commit_subjects": []
        }
    
    merge_base = get_merge_base(repo_path, sha_a, sha_b)
    ahead, behind = count_ahead_behind(repo_path, sha_a, sha_b, merge_base)
    relationship = determine_relationship(merge_base, ahead, behind)
    
    changed_paths = get_changed_paths(repo_path, sha_a, sha_b, merge_base)
    commit_subjects = get_commit_subjects(repo_path, sha_a, sha_b, merge_base)
    
    return {
        "ref_a": ref_a,
        "ref_b": ref_b,
        "ref_a_sha": sha_a,
        "ref_b_sha": sha_b,
        "relationship": relationship,
        "merge_base": merge_base,
        "ahead_of_b": ahead,
        "behind_b": behind,
        "changed_paths": changed_paths,
        "commit_subjects": commit_subjects
    }

def get_remote_urls(repo_path):
    """Get remote URLs."""
    try:
        output = run_git(repo_path, "remote", "-v")
        remotes = {}
        for line in output.split('\n'):
            if '(fetch)' in line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    name = parts[0].split()[0]
                    url = parts[1].split()[0]
                    remotes[name] = url
        return remotes
    except subprocess.CalledProcessError:
        return {}

def main():
    parser = argparse.ArgumentParser(description="Read-only Git lineage analyzer")
    parser.add_argument("--repo", required=True, help="Repository path")
    parser.add_argument("--ref-a", required=True, help="First ref")
    parser.add_argument("--ref-b", required=True, help="Second ref")
    parser.add_argument("--output", help="Output file (default: stdout)")
    
    args = parser.parse_args()
    
    repo_path = Path(args.repo).resolve()
    if not repo_path.exists():
        print(f"Error: Repository path does not exist: {repo_path}", file=sys.stderr)
        sys.exit(1)
    
    comparison = analyze_comparison(repo_path, args.ref_a, args.ref_b)
    
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analyzer_version": ANALYZER_VERSION,
        "repository": {
            "path": str(repo_path),
            "remote_urls": get_remote_urls(repo_path)
        },
        "comparisons": [comparison],
        "warnings": []
    }
    
    output = json.dumps(report, indent=2, sort_keys=True)
    
    if args.output:
        Path(args.output).write_text(output)
        print(f"Report written to {args.output}")
    else:
        print(output)

if __name__ == "__main__":
    main()
