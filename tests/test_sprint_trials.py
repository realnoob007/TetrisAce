"""Semantic checks for information boundaries, loss injection and paired comparisons."""

import json

import pytest

from tetris_ai import sprint_trials as trials
from tetris_ai.arena import _SPAWN, Arena
from tetris_ai.sprint_results import FROZEN, load_group, paired
from tetris_ai.sprint_study import play as original


def test_exact_peek_is_a_non_mutating_instrument():
    p = Arena(50, solo=True)._players[0]
    state, queue = p.rng.getstate(), tuple(p.queue)
    expected = trials.exact_previews(p, 100)
    assert state == p.rng.getstate() and queue == tuple(p.queue)
    assert tuple(p.draw() for _ in range(100)) == expected


def test_nested_conditional_paths_and_unknown_pieces():
    for index in range(1, 15):
        known = list(_SPAWN) * 3
        seq, visible = known[:index], known[index : index + 2]
        tail = trials.sample_tail(seq, visible, 14)
        assert tail[:4] == trials.sample_tail(seq, visible, 4)
        total = seq + visible + list(tail)
        for k in range(0, len(total) - 6, 7):
            assert set(total[k : k + 7]) == set(_SPAWN)
    with pytest.raises(ValueError):
        trials.sample_tail(["T"], ("T", "I"), 4)


def test_rgb_arms_do_not_read_the_exact_preview(monkeypatch):
    def fail(*_):
        raise AssertionError("hidden queue access")

    monkeypatch.setattr(trials, "exact_previews", fail)
    for arm in ("d1", "d3", "net", "ols", "mix", "parallel", "batch", "sample5", "sample7", "sample14"):
        assert trials.play("depth", 620000, arm, limit=2)["outcome"] == "timeout"


def test_clean_schedulers_and_unmodified_baseline():
    ref = original(620000, 2)
    rows = [trials.play("depth", 620000, name) for name in ("d3", "parallel", "batch")]
    assert ref.ticks == rows[0]["ticks"]
    assert rows[0]["ticks"] > rows[1]["ticks"] > rows[2]["ticks"]
    assert len({r["trajectory"] for r in rows}) == 1
    assert all(r["presses"] == ref.presses and r["errors"] == 0 for r in rows)


def test_captured_failure_has_a_counted_penalty():
    d = load_group(trials.DATA / "depth.csv", "depth")
    assert trials.play("depth", 620075, "d1") == d["d1"][620075]
    p = paired(d["d3"], d["d1"])
    assert (p["n"], p["faster"], p["capped_delta"]) == (99, 80, -1.2)
    with pytest.raises(ValueError, match="Unmatched"):
        paired({1: None}, {2: None})


def test_stress_loss_is_reproducible():
    saved = json.loads(FROZEN.read_bytes())["trace_660073"]
    for name in ("p1-parallel", "p1-batch"):
        trace = []
        row = trials.play("stress", 660073, name, trace=trace)
        assert trace == saved[name]
        failed = [r["piece"] for r in trace if not r["matched"]]
        if name == "p1-batch":
            assert failed == [66, 69, 82, 98] and row["outcome"] == "topout"
            assert trace[97]["lines"] == 28 and not trace[97]["hard"]
        else:
            assert not failed and trace[97]["lines"] == 38 and row["outcome"] == "finish"


def test_reject_incomplete_or_corrupt_inputs(tmp_path):
    source = (trials.DATA / "depth.csv").read_text().splitlines()
    bad = tmp_path / "depth.csv"
    for lines in (
        source[:-1],
        source + [source[1]],
        [source[0], source[1].replace("finish", "timeout")],
    ):
        bad.write_text("\n".join(lines))
        with pytest.raises(ValueError):
            load_group(bad, "depth")


def test_missed_clock_slots_advance_without_a_key(monkeypatch):
    class LateClock:
        def wait(self, ticks):
            pass

        def due(self):
            return 3

        def elapsed(self):
            return 100000000

    monkeypatch.setattr(trials, "Clock", LateClock)
    row = trials.play("realtime", 650000, "batch", limit=3)
    assert (row["missed"], row["ticks"], row["presses"]) == (3, 3, 0)
    assert row["outcome"] == "timeout"
