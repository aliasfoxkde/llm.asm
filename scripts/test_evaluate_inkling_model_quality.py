#!/usr/bin/env python3
"""Deterministic tests for model-quality evaluation."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluate_inkling_model_quality import (
    EvaluationReport,
    QualityMetric,
    compute_logit_similarity,
    compute_perplexity,
    evaluate_model_quality,
)


class ModelQualityEvaluationTest(unittest.TestCase):
    def test_compute_perplexity(self) -> None:
        logits = [[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]]
        targets = [2, 2]
        perplexity = compute_perplexity(logits, targets)
        self.assertGreater(perplexity, 0)
        self.assertNotEqual(perplexity, float("inf"))

    def test_compute_perplexity_empty(self) -> None:
        perplexity = compute_perplexity([], [])
        self.assertEqual(perplexity, float("inf"))

    def test_compute_logit_similarity_identical(self) -> None:
        logits = [1.0, 2.0, 3.0]
        similarity = compute_logit_similarity(logits, logits)
        self.assertAlmostEqual(similarity, 1.0, places=5)

    def test_compute_logit_similarity_different(self) -> None:
        baseline = [1.0, 0.0, 0.0]
        actual = [0.0, 1.0, 0.0]
        similarity = compute_logit_similarity(baseline, actual)
        self.assertAlmostEqual(similarity, 0.0, places=5)

    def test_compute_logit_similarity_length_mismatch(self) -> None:
        baseline = [1.0, 2.0, 3.0]
        actual = [1.0, 2.0]
        similarity = compute_logit_similarity(baseline, actual)
        self.assertEqual(similarity, 0.0)

    def test_evaluate_model_quality(self) -> None:
        # Create temporary artifact
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test artifact")
            f.flush()
            artifact_path = Path(f.name)

        try:
            report = evaluate_model_quality(
                model_revision="rev123",
                artifact_path=artifact_path,
                prompts=["test prompt 1", "test prompt 2"],
                baseline_metrics={"perplexity": 10.0, "logit_similarity": 0.95},
            )

            self.assertEqual(report.model_revision, "rev123")
            self.assertEqual(report.prompts_evaluated, 2)
            self.assertEqual(len(report.metrics), 2)
            self.assertIsNotNone(report.quantization_drift)
            self.assertEqual(report.graph_errors, 0)
            self.assertEqual(report.state_errors, 0)
        finally:
            artifact_path.unlink()

    def test_evaluate_model_quality_sha256(self) -> None:
        # Create temporary artifact
        artifact_content = b"test artifact for hashing"
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(artifact_content)
            f.flush()
            artifact_path = Path(f.name)

        try:
            expected_sha256 = hashlib.sha256(artifact_content).hexdigest()
            report = evaluate_model_quality(
                model_revision="rev123",
                artifact_path=artifact_path,
                prompts=["test"],
                baseline_metrics={},
            )
            self.assertEqual(report.artifact_sha256, expected_sha256)
        finally:
            artifact_path.unlink()

    def test_quality_metric_delta(self) -> None:
        metric = QualityMetric(
            name="test",
            value=10.5,
            baseline=10.0,
            delta=0.5,
            unit="",
        )
        self.assertEqual(metric.delta, 0.5)
        self.assertEqual(metric.value - metric.baseline, metric.delta)

    def test_evaluation_report_limitations(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test")
            f.flush()
            artifact_path = Path(f.name)

        try:
            report = evaluate_model_quality(
                model_revision="rev123",
                artifact_path=artifact_path,
                prompts=["test"],
                baseline_metrics={},
            )
            self.assertGreater(len(report.limitations), 0)
            self.assertIn("simulated", report.limitations[0].lower())
        finally:
            artifact_path.unlink()


if __name__ == "__main__":
    unittest.main()