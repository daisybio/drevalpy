"""Tests for ``drevalpy.evaluation._pairs``: the constant rule.

``Pairs`` and ``group_pairs`` are tested through ``evaluate`` and ``evaluate_per_group`` in
``test_scoring.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from drevalpy.evaluation._pairs import is_constant


class TestIsConstant:
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            (np.full(5, 2.5), True),
            (np.array([0.0, 5e-7]), True),
            (np.array([0.0, 2e-6]), False),
            (np.array([1e5, 1e5 + 0.5]), True),
            (np.array([1e5, 1e5 + 5.0]), False),
            (np.array([-1e5, -1e5 + 0.5]), True),
            (np.array([1.0, 2.0, 3.0]), False),
            (np.array([7.0]), True),
        ],
    )
    def test_edge_cases(self, values: np.ndarray, expected: bool) -> None:
        assert is_constant(values) is expected

    def test_the_verdict_does_not_depend_on_order(self) -> None:
        """Comparing every value with ``values[0]`` used to make the verdict depend on the first one."""
        rng = np.random.default_rng(0)
        for values in (np.array([0.0, 5e-7, 5e-7, 0.0]), 1e5 + np.array([0.0, 0.9, 0.3]), np.array([-1e5, 1e5, 0.0])):
            assert len({is_constant(rng.permutation(values)) for _ in range(30)}) == 1
