# Multi-metric Pareto profile comparison v1

`scripts/pareto_profiles.py` computes a Pareto frontier from measured candidate records with nine explicit axes: quality score, aggregate throughput, per-session throughput, TTFT, p95 latency, RAM, VRAM, transfer time and reliability rate. Each axis has a declared maximize/minimize direction. Candidates missing any axis are excluded with a complete missing-metric list; the tool never fills a missing dimension from another measure.

Without objective weights, the tool returns the full frontier and comparisons but no selected profile. An optional weights document can assign nonnegative importance to any subset of axes, with weights summing to one. The resulting selection uses min-max normalized values over the supplied candidate set, reports every weighted contribution and pairwise difference from the selected profile, and warns that the score is candidate-set dependent. This does not claim cross-run comparability.

Quality and reliability values must be independently measured in `[0, 1]`. Token identity parity remains only a hard eligibility check; repeatability is not converted into reliability. Physical-gate and provenance validation must happen before supplying candidates to this comparator.

The repository does not currently contain a real profile candidate set with all nine metric values measured under one matched protocol. Existing Qwen3 search data supports throughput and parity but lacks the complete objective vector. Therefore the implementation and synthetic tests do not close P4.13 or select a production profile.

Implementation/tests: `scripts/pareto_profiles.py`, `scripts/test_pareto_profiles.py`, `make test-pareto-profiles`.
