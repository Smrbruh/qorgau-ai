"""Optimal linear assignment (Hungarian / shortest augmenting path).

ByteTrack's association steps require an optimal assignment between track and
detection sets. Rather than pulling in SciPy for one function, this module keeps
a compact O(n^3) implementation with potentials, which is exact for rectangular
matrices. It is unit-tested against brute-force enumeration on small matrices.

Reference: the classical shortest-augmenting-path Hungarian algorithm (Kuhn /
Munkres, as popularised by Jonker-Volgenant); implemented here from the
algorithm description, no third-party code copied.
"""

from __future__ import annotations

import numpy as np

__all__ = ["linear_sum_assignment", "INFEASIBLE_COST"]

#: Cost substituted for forbidden pairs (class mismatch). Large but finite so the
#: algorithm stays numerically well-defined.
INFEASIBLE_COST = 1e6


def linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(row_indices, col_indices)`` minimising total assignment cost.

    The input must be a 2-D array with finite entries (use
    :data:`INFEASIBLE_COST` for forbidden pairs). For an ``n x m`` matrix with
    ``n <= m`` the result contains ``n`` pairs; every row is assigned exactly
    once and no column is reused.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError(f"cost matrix must be 2-D, got shape {cost.shape}")
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost matrix must contain only finite values")
    transposed = False
    if cost.shape[0] > cost.shape[1]:
        cost = cost.T
        transposed = True
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if n == 1:
        col = int(np.argmin(cost[0]))
        rows, cols = np.array([0], dtype=np.int64), np.array([col], dtype=np.int64)
        return (cols, rows) if transposed else (rows, cols)

    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)  # p[j] = row (1-based) matched to column j
    way = np.zeros(m + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            if not np.isfinite(delta):
                break  # pragma: no cover - only reachable with all-inf columns
            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1

    rows: list[int] = []
    cols: list[int] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            rows.append(int(p[j]) - 1)
            cols.append(j - 1)
    row_arr = np.asarray(rows, dtype=np.int64)
    col_arr = np.asarray(cols, dtype=np.int64)
    if transposed:
        return col_arr, row_arr
    return row_arr, col_arr
