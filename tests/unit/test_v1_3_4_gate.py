"""V1.3.4 validation-gate tests: global IDF1 and frozen selection rule."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from v1_3_4_validation import idf1_global, select_candidate  # noqa: E402


def test_idf1_perfect_identity():
    gt = [{"ids": [1], "boxes": [[0, 0, 10, 10]]}] * 3
    pred = [{"ids": [7], "boxes": [[0, 0, 10, 10]]}] * 3
    result = idf1_global(gt, pred)
    assert result["idf1"] == pytest.approx(1.0)
    assert result["idtp"] == 3.0


def test_idf1_penalises_fragmented_identity():
    gt = [{"ids": [1], "boxes": [[0, 0, 10, 10]]}] * 4
    pred = [{"ids": [index + 1], "boxes": [[0, 0, 10, 10]]} for index in range(4)]
    result = idf1_global(gt, pred)
    assert result["idf1"] == pytest.approx(0.25)
    assert result["idtp"] == 1.0


def test_idf1_no_predictions():
    gt = [{"ids": [1], "boxes": [[0, 0, 10, 10]]}]
    assert idf1_global(gt, [{"ids": [], "boxes": []}])["idf1"] == 0.0


def test_selection_respects_precision_floor_and_maximises_f1():
    sweep = [
        {"threshold": 0.2, "precision": 0.50, "f1": 0.70, "map50": 0.60},
        {"threshold": 0.3, "precision": 0.70, "f1": 0.64, "map50": 0.55},
        {"threshold": 0.4, "precision": 0.85, "f1": 0.60, "map50": 0.50},
    ]
    selected = select_candidate(sweep, precision_floor=0.55)
    assert selected["threshold"] == 0.3


def test_selection_falls_back_when_nothing_meets_floor():
    sweep = [{"threshold": 0.2, "precision": 0.40, "f1": 0.65, "map50": 0.5}]
    assert select_candidate(sweep, precision_floor=0.55)["threshold"] == 0.2
