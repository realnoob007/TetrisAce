"""Regression checks for the held-out local Arena transfer experiment."""

import numpy as np
import pytest

from tetris_ai.arena import HARD, Arena
from tetris_ai.landing_policy import LandingPolicy
from tetris_ai.sprint_transfer import _Meter, paired, play, read_rows, summarize, validate


def test_replay_first_seed_and_check_seat_order():
    rows = validate(read_rows())
    assert list(paired(640000)) == rows[:2]
    summary = summarize(rows[::-1])
    assert summary["games"] == summary["snapshot_games"] == 128
    assert (summary["d3"]["wins"], summary["d1"]["wins"], summary["timeouts"]) == (118, 8, 2)
    assert summary["d3_win_pct_ci95"] == [84.375, 98.4375]
    assert summary["lines_delta_per_minute"] == pytest.approx(15.7353)
    assert summary["d3"]["height10"] < summary["d1"]["height10"]


def test_invalid_schedule_attack_and_asymmetric_seats_are_rejected():
    rows = read_rows()
    with pytest.raises(ValueError, match="both seats"):
        validate(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        validate(rows + rows[:1])
    with pytest.raises(ValueError, match="attack accounting"):
        validate([dict(rows[0], d3_sent=9999), *rows[1:]])
    with pytest.raises(ValueError, match="seat asymmetry"):
        validate([dict(rows[0], d1_lines=9999), *rows[1:]])


def test_controller_receives_only_own_rgb_and_timeout_is_retained(monkeypatch):
    # At spawn the two same-seed wells are identical. Check the policy boundary,
    # including the HUD and two visible previews used for pose tracking.
    expected = Arena(640000).observe(0)[:, :64]
    seen = []

    def act(self, frame, hidden):
        assert hidden is None
        assert np.array_equal(frame, expected)
        seen.append(self.previews)
        return 0, None

    monkeypatch.setattr(LandingPolicy, "act", act)
    row = play(640000, 1, limit=1)
    assert seen == [0, 2]
    assert row["ticks"] == 1 and row["d3_dead"] == row["d1_dead"] == 0
    assert row["d3_height10"] == row["d1_height10"] == -1


def test_meter_preserves_real_queue_cancellation_and_same_tick_clash():
    arena = Arena(11)
    # Both wells will clear a quad through the same gap. Seat 0 must first
    # spend two rows on pending garbage. The other two attacks then collide.
    p, q = arena._players
    for player in (p, q):
        player.spawn("I")
        player.rotation = 1
        player.board[-4:] = 8
        player.board[-4:, 5] = 0
    a, b = _Meter(p), _Meter(q)
    p.receive(2)
    arena.step(HARD, HARD)
    assert a.produced == b.produced == 4
    assert a.cancelled == 2 and b.cancelled == 0
    assert a.counters(b.received)["clashed"] == b.counters(a.received - 2)["clashed"] == 2
    assert len(p.garbage) == 2 and not q.garbage
    arena.step(0, 0)
    arena.step(HARD, HARD)
    assert a.counters(b.received)["risen"] == 2
