"""Tests for scripts/quant_sim.py pure functions (deq, fake_quant, lsm).

These are the NumPy quantization primitives used by the offline activation-
quantization study; they have no model or hardware dependency.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from quant_sim import deq, fake_quant, lsm


class TestDeq:
    def test_round_trip_shape(self):
        M, K = 4, 64
        wq = np.zeros((M, K), dtype=np.int8)
        ws = np.ones((M, K // 32), dtype=np.float32)
        result = deq(wq, ws)
        assert result.shape == (M, K)
        assert result.dtype == np.float32

    def test_scale_applied(self):
        M, K = 1, 32
        wq = np.ones((M, K), dtype=np.int8)
        ws = np.full((M, K // 32), 2.0, dtype=np.float32)
        result = deq(wq, ws)
        np.testing.assert_allclose(result, 2.0, rtol=1e-6)

    def test_negative_weights(self):
        M, K = 1, 32
        wq = -np.ones((M, K), dtype=np.int8)
        ws = np.ones((M, K // 32), dtype=np.float32)
        result = deq(wq, ws)
        np.testing.assert_allclose(result, -1.0, rtol=1e-6)

    def test_multiple_blocks(self):
        M, K = 2, 96
        wq = np.zeros((M, K), dtype=np.int8)
        ws = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        result = deq(wq, ws)
        assert result.shape == (M, K)


class TestFakeQuant:
    def test_identity_for_small_values(self):
        # Values well within int8 range should round-trip closely (K must be >= g)
        x = np.array(
            [
                [
                    1.0,
                    -1.0,
                    0.5,
                    -0.5,
                    0.1,
                    -0.1,
                    0.2,
                    -0.2,
                    0.3,
                    -0.3,
                    0.4,
                    -0.4,
                    0.5,
                    -0.5,
                    0.6,
                    -0.6,
                    0.7,
                    -0.7,
                    0.8,
                    -0.8,
                    0.9,
                    -0.9,
                    1.0,
                    -1.0,
                    0.05,
                    -0.05,
                    0.15,
                    -0.15,
                    0.25,
                    -0.25,
                    0.35,
                    -0.35,
                ]
            ],
            dtype=np.float32,
        )
        result = fake_quant(x, 32)
        np.testing.assert_allclose(result, x, atol=0.01)

    def test_clipping(self):
        # Large values get clipped to ±127 * scale (K must be >= g)
        x = np.array([[1000.0, -1000.0] + [0.0] * 30], dtype=np.float32)
        result = fake_quant(x, 32)
        # scale = 1000/127 ≈ 7.87; q clipped to ±127; y = 127 * 7.87 ≈ 1000
        assert np.all(np.abs(result) <= 1000.0 + 1e-3)

    def test_zero_block(self):
        x = np.zeros((1, 32), dtype=np.float32)
        result = fake_quant(x, 32)
        np.testing.assert_allclose(result, 0.0, atol=1e-7)

    def test_shape_preserved(self):
        x = np.random.randn(3, 128).astype(np.float32)
        result = fake_quant(x, 32)
        assert result.shape == x.shape
        assert result.dtype == np.float32

    def test_group_size_128(self):
        x = np.random.randn(1, 128).astype(np.float32)
        result = fake_quant(x, 128)
        assert result.shape == x.shape

    def test_with_shifts(self):
        x = np.random.randn(1, 64).astype(np.float32)
        e = np.zeros(2, dtype=np.int32)  # 64/32 = 2 blocks
        result = fake_quant(x, 32, e=e)
        assert result.shape == x.shape
        # With e=0, shifts are identity
        np.testing.assert_allclose(result, fake_quant(x, 32), rtol=1e-5)

    def test_nonzero_shifts(self):
        x = np.ones((1, 64), dtype=np.float32)
        e = np.array([1, 0], dtype=np.int32)  # first block shifted by 2^-1
        result = fake_quant(x, 32, e=e)
        # First block: x * 2^-1 = 0.5, quantized, then / 2^-1 = back to ~1.0
        # Second block: unchanged
        assert result.shape == (1, 64)


class TestLsm:
    def test_basic(self):
        z = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        result = lsm(z)
        assert result.shape == (1, 3)
        # lsm returns log-softmax: log(exp(z) / sum(exp(z)))
        # For [1,2,3]: log(sum(exp)) ≈ 3.4076; log-softmax = z - 3.4076
        expected = np.array([1.0, 2.0, 3.0]) - np.log(np.exp([1.0, 2.0, 3.0]).sum())
        np.testing.assert_allclose(result[0], expected, atol=1e-5)

    def test_numerically_stable(self):
        # Large values should not overflow
        z = np.array([[1000.0, 1001.0, 1002.0]], dtype=np.float32)
        result = lsm(z)
        assert np.all(np.isfinite(result))

    def test_batch(self):
        z = np.random.randn(4, 10).astype(np.float32)
        result = lsm(z)
        assert result.shape == (4, 10)
        assert np.all(np.isfinite(result))

    def test_softmax_sums_to_one(self):
        z = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        log_probs = lsm(z)
        probs = np.exp(log_probs)
        np.testing.assert_allclose(probs.sum(), 1.0, rtol=1e-5)

    def test_dtype_float64(self):
        z = np.array([[1.0, 2.0]], dtype=np.float32)
        result = lsm(z)
        assert result.dtype == np.float64


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
