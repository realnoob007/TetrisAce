"""Reconstruct planned contrasts, ties and failure penalties in the replication."""

import csv
import json

import numpy as np
import pytest

from tetris_ai.sprint_replication import (
    ARMS,
    DATA,
    STREAMS,
    block,
    contrast,
    holm,
    report,
    sign_probability,
    summarize,
)
from tetris_ai.sprint_results import STRINGS


def records():
    with (DATA / "replication.csv").open(encoding="ascii", newline="") as f:
        return [
            {k: v if k in STRINGS or k == "arm" else int(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def test_published_schedule_replays_and_recomputes():
    doc = report(DATA)
    assert doc == json.loads((DATA / "replication.json").read_bytes())
    assert doc["trials"] == 1400 and doc["streams"] == 200
    assert all(r["finish"] == 200 and r["errors"] == 0 for r in doc["arms"].values())
    assert block(STREAMS[0]) == records()[: len(ARMS)]
    assert doc["comparisons"]["ols"]["p_holm"] == pytest.approx(0.17726050181232592)
    assert doc["comparisons"]["d3"]["ci95"] == [-0.06, 0.073333]


def test_sign_test_removes_ties_and_holm_is_monotone():
    assert sign_probability(3, 0) == sign_probability(0, 3) == 0.25
    assert sign_probability(0, 0) == 1
    assert sign_probability(1, 1) == 1
    test = contrast(np.array([-1, 0, 2, 2]), np.arange(4)[None])
    assert (test["faster"], test["tied"], test["slower"]) == (1, 1, 2)
    a, b = {"p_sign": 0.025}, {"p_sign": 0.04}
    holm([b, a])
    assert a["p_holm"] == b["p_holm"] == 0.05


def test_failure_receives_the_cap_and_missing_streams_are_rejected():
    rows = records()
    for r in rows:
        if r["arm"] == "ols":
            r.update(outcome="topout", ticks=50, lines=5)
    result = summarize(rows)
    assert result["arms"]["ols"]["median_capped_seconds"] == 90.0
    assert result["comparisons"]["ols"]["faster"] == len(STREAMS)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[:-1])
    with pytest.raises(ValueError, match="Invalid schedule"):
        summarize(rows + [rows[0]])
