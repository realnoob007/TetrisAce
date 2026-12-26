"""Check the post hoc diagnostics without recomputing all teacher trajectories in unit tests."""

import json

import numpy as np
import pytest

from tetris_ai.sprint_diagnostics import (
    PUBLISHED,
    TOL,
    _rate_differences,
    collisions,
    compare,
    controls,
    example,
    transfer_rates,
)
from tetris_ai.sprint_transfer import read_rows


def test_only_within_group_score_conflicts_count():
    features = np.array([[1], [1], [2], [2], [3]])
    out = collisions(features, [0, TOL, 3, 1, 4])
    assert (out["feature_groups"], out["conflict_groups"]) == (3, 1)
    assert out["conflict_candidates"] == 2
    assert out["conflict_positions"] == 1
    assert out["best_conflict_positions"] == 0
    assert collisions(features, [0, 1, 3, 2, 0])["best_conflict_positions"] == 1
    assert collisions(features, [0, 0, 3, 3, 1])["conflict_groups"] == 0
    with pytest.raises(ValueError):
        collisions(features, [0])


def test_teacher_can_separate_two_indistinguishable_roots():
    case = example()
    assert case == json.loads(PUBLISHED.read_bytes())["example"]
    assert case["optimal_count"] == 1
    assert case["features"] == [0, 0, -4, -4, -2, 3]
    a, b = case["best"], case["alternative"]
    assert (a["left_column"], b["left_column"]) == (4, 2)
    assert a["board"][-2:] == ["....#.....", "...###...."]
    assert b["board"][-2:] == ["..#.......", ".###......"]
    assert a["teacher_raw"] > b["teacher_raw"]
    assert a["teacher_calibrated"] > b["teacher_calibrated"]
    assert a["network"] == b["network"] and a["ols"] == b["ols"]


def test_timing_identity_must_hold_per_pair():
    row = dict(
        presses=3, shifts=1, turns=1, drops=1, pieces=1, outcome="finish", trajectory="x", ticks=3
    )
    ref = {1: row, 2: row}
    change = {1: dict(row, ticks=3, combined=1), 2: dict(row, ticks=1, combined=1)}
    result = compare(ref, change, timing=True)
    assert result["saved_ticks"] == result["combined_ticks"] == 2
    assert result["exact_tick_identity"] == 0
    with pytest.raises(ValueError, match="paired"):
        compare(ref, {2: row}, timing=True)


def test_complete_controller_pairs_match_frozen_results():
    records = controls()
    assert records == json.loads(PUBLISHED.read_bytes())["controls"]
    for key, group in records.items():
        assert group["same_counts"] == group["same_path"] == group["both_finished"] == 100
        if key in ("main", "holdout"):
            assert group["exact_tick_identity"] == group["pairs"]
        else:
            assert group["saved_ticks"] < 0


def test_duration_weighting_can_reverse_the_sign():
    # A short game with +6 rows/min and a longer game with -4 rows/min.
    rates = _rate_differences(np.array([3, -4]), np.array([900, 1800]))
    assert rates["equal_seed"] == 1
    assert rates["duration_weighted"] == pytest.approx(-2 / 3)
    assert rates["equal_minus_weighted"] == pytest.approx(5 / 3)


def test_paired_transfer_bootstrap_reproduces_published_duration_rates():
    rows = read_rows()
    result = transfer_rates(rows[::-1])
    assert result == json.loads(PUBLISHED.read_bytes())["transfer"]
    assert result["seeds"] == 64 and result["games"] == 128
    original = json.loads(PUBLISHED.with_name("results.json").read_bytes())["transfer"]
    for metric, estimates in result["d3_minus_d1_per_minute"].items():
        key = f"{metric}_delta_per_minute"
        assert estimates["duration_weighted"] == {
            "estimate": original[key],
            "ci95": original[f"{key}_ci95"],
        }
        if metric in ("produced", "sent"):
            assert estimates["duration_weighted"]["estimate"] < 0 < estimates["equal_seed"]["estimate"]
            low, high = estimates["equal_seed"]["ci95"]
            assert low < 0 < high
    with pytest.raises(ValueError, match="both seats"):
        transfer_rates(rows[:-1])
