"""Optimal assignment used by the ByteTrack association stages."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qorgau.vision.assignment import INFEASIBLE_COST, linear_sum_assignment


def brute_force(cost: np.ndarray) -> float:
    """Minimum total cost by enumerating permutations (small matrices only)."""
    rows, cols = cost.shape
    best = float("inf")
    if rows <= cols:
        for perm in itertools.permutations(range(cols), rows):
            best = min(best, sum(cost[i, perm[i]] for i in range(rows)))
    else:
        for perm in itertools.permutations(range(rows), cols):
            best = min(best, sum(cost[perm[j], j] for j in range(cols)))
    return best


@pytest.mark.parametrize("seed", range(8))
def test_matches_brute_force_optimum(seed):
    rng = np.random.default_rng(seed)
    cost = rng.random((3, 4))
    rows, cols = linear_sum_assignment(cost)
    assert len(rows) == 3
    assert len(set(rows.tolist())) == 3
    assert len(set(cols.tolist())) == 3
    assert cost[rows, cols].sum() == pytest.approx(brute_force(cost))


def test_square_matrix_matches_brute_force():
    rng = np.random.default_rng(42)
    cost = rng.random((4, 4))
    rows, cols = linear_sum_assignment(cost)
    assert cost[rows, cols].sum() == pytest.approx(brute_force(cost))


def test_tall_matrix_is_transposed_internally():
    rng = np.random.default_rng(7)
    cost = rng.random((5, 3))
    rows, cols = linear_sum_assignment(cost)
    assert len(rows) == 3
    assert cost[rows, cols].sum() == pytest.approx(brute_force(cost))


def test_diagonal_assignment_is_found_when_it_is_unique():
    # Any permutation of a true identity matrix also costs zero, so use a matrix
    # whose diagonal is the unique optimum.
    cost = np.array([[0.0, 9.0, 9.0], [9.0, 0.0, 9.0], [9.0, 9.0, 0.0]])
    rows, cols = linear_sum_assignment(cost)
    assert set(zip(rows.tolist(), cols.tolist(), strict=True)) == {(0, 0), (1, 1), (2, 2)}


def test_single_row_picks_the_minimum():
    rows, cols = linear_sum_assignment(np.array([[5.0, 1.0, 3.0]]))
    assert rows.tolist() == [0]
    assert cols.tolist() == [1]


def test_empty_matrix():
    rows, cols = linear_sum_assignment(np.zeros((0, 4)))
    assert rows.size == 0 and cols.size == 0


def test_forbidden_pairs_are_avoided():
    cost = np.array([[0.1, INFEASIBLE_COST], [0.2, 0.3]])
    rows, cols = linear_sum_assignment(cost)
    pairs = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    assert pairs[0] == 0
    assert pairs[1] == 1


def test_non_finite_cost_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        linear_sum_assignment(np.array([[0.0, np.inf]]))
