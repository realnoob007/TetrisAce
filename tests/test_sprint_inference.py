"""Numerical and pairing checks for the post hoc 40L comparisons."""

import json

import numpy as np
import pytest

from tetris_ai.sprint_inference import FROZEN, compute, exact_p, fault_effect, holm, iqm, time_effect


def test_conditional_exact_tests_and_holm_order():
    assert exact_p(0, 0) == exact_p(1, 1) == 1
    assert exact_p(0, 5) == 2 / 32
    assert exact_p(1, 5) == exact_p(5, 1) == 2 * (1 + 6) / 64
    p_values = [0.41, 0.013, 0.01, 0.013, 0.9]
    # The running maximum keeps adjacent adjusted values monotone, including ties.
    assert holm(p_values) == pytest.approx([0.82, 0.052, 0.05, 0.052, 0.9])
    assert holm([0.011, 0.01, 0.99]) == pytest.approx([0.03, 0.03, 0.99])


def test_trimmed_mean_removes_integer_tails_and_retains_ties():
    assert iqm([3, 1]) == 2
    assert iqm([10, 2, 100, 2, -1]) == pytest.approx(14 / 3)
    assert iqm(np.array([[4, 2, 3, 1], [9, 9, 1, 9]])) == pytest.approx([2.5, 9])
    with pytest.raises(ValueError, match="completed pairs"):
        iqm([])


def test_time_signs_exclude_ties_and_failed_runs_only_from_primary_effect():
    a = {i: {"ticks": t, "outcome": "finish"} for i, t in enumerate([60, 60, 90, 30])}
    b = {i: {"ticks": 90, "outcome": "finish"} for i in reversed(range(4))}
    a[3]["outcome"] = "topout"
    result = time_effect(a, b)
    assert (result["faster"], result["tied"], result["slower"]) == (2, 1, 0)
    assert result["p_raw"] == 0.5
    assert result["n"] == 3 and result["iqm_s"] == pytest.approx(-2 / 3, abs=1e-6)
    capped = result["capped"]
    assert (capped["n"], capped["slower"], capped["iqm_s"]) == (4, 1, -0.5)
    assert "p_raw" not in capped
    assert time_effect(dict(reversed(a.items())), b) == result
    with pytest.raises(ValueError, match="seed sets"):
        time_effect(a, {0: b[0]})


def test_mcnemar_counts_discordant_runs_not_failed_locks():
    a = {i: {"errors": v} for i, v in enumerate([4, 7, 0, 3, 0])}
    b = {i: {"errors": v} for i, v in enumerate([0, 0, 1, 10, 0])}
    diff = fault_effect(a, b)
    assert (diff["a_only"], diff["b_only"], diff["both"], diff["neither"]) == (2, 1, 1, 1)
    assert diff["p_raw"] == 1
    assert diff["risk_diff_pp"] == 20 and fault_effect(b, a)["risk_diff_pp"] == -20
    assert fault_effect(a, a)["risk_ci95_pp"] == [0, 0]


def test_frozen_eleven_test_family_rebuilds_from_five_csvs():
    result = compute()
    assert json.loads(FROZEN.read_bytes()) == result
    assert len(result["sha256"]) == 5
    family = [r for key in ("main", "holdout", "stress") for r in result[key].values()]
    assert len(family) == 11 and all(0 < r["p_raw"] <= r["p_holm"] <= 1 for r in family)
    assert result["main"]["sample14-sample7"]["tied"] == 80
    assert result["main"]["parallel-d3"]["p_holm"] == 11 * 2**-99
    assert result["main"]["d3-d1"]["capped"]["iqm_s"] == -1.09
    assert result["holdout"]["net-ols"]["p_holm"] == 1
    assert result["stress"]["p1-batch-p1-parallel"]["risk_diff_pp"] == 57
