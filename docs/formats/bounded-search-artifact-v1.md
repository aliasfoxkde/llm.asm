# Bounded-search artifact v1

`bounded-search-artifact-v1` is an immutable, restartable archive for a completed or bounded-stop P4.9 CPU/GPU search. It preserves the original measurements, selected and near-best configurations, descriptive repeatability, hardware/model/runtime identity and every raw probe log. It does not apply a runtime profile or certify model quality.

## Store layout and identity

`scripts/bounded_search_artifacts.py persist` writes an atomic directory:

```text
<store-root>/<search-key>/<artifact-id>/
  manifest.json
  result.json
  raw/<candidate-hash>-repeat-<index>.log
```

The `search-key` is SHA-256 of canonical JSON containing the search schema, source commit, search-tool and runtime-binary hashes, model and hardware fingerprints, GPU UUID/power limit when applicable, policy, probe dimensions, candidate configurations and eligibility. It identifies compatible inputs; it is not proof that the runtime still supports them.

The `artifact-id` additionally commits to the exact source result and copied raw-log digests, so repeated runs with the same inputs remain separate artifacts. The manifest digest, stored result digest and every raw log digest are checked before verification or reuse. Raw paths in the archived result are relative to the artifact directory.

## Candidate confidence

The manifest saves the selected best configuration and all near-best alternatives. For each candidate it records valid repeat count, score median/range, sample standard deviation and coefficient of variation. `confidence` is a **descriptive repeatability label**, not a statistical confidence interval or quality score:

- `high`: at least five valid repeats and coefficient of variation at most 5%;
- `moderate`: at least three valid repeats and coefficient of variation at most 10%;
- `low`: fewer repeats, larger variation, or no computable variation.

Consumers should retain the full measurements and avoid treating this label as evidence of a statistically significant speedup.

## Commands

```sh
python3 scripts/bounded_search_artifacts.py persist \
  --result run/search.json --store-root ~/.local/share/llm.asm/searches

python3 scripts/bounded_search_artifacts.py verify \
  --artifact ~/.local/share/llm.asm/searches/<search-key>/<artifact-id>

python3 scripts/bounded_search_artifacts.py reuse \
  --store-root ~/.local/share/llm.asm/searches --artifact-id <artifact-id> \
  --output run-reused \
  --hardware-sha256 <hardware-digest> --model-sha256 <model-digest> \
  --runtime-binary-sha256 <binary-digest> --source-commit <commit>
```

`reuse` verifies all archived digests and any supplied expected identity fields, then restores the result and raw logs without launching an evaluator. Existing destinations are rejected. A mismatch requires a fresh search or explicit investigation; artifacts never silently overwrite one another. Reuse does not imply or perform profile application.

The machine-readable manifest is validated by [the v1 JSON Schema](bounded-search-artifact-v1.schema.json) and deterministic tests in `scripts/test_bounded_search_artifacts.py`.
