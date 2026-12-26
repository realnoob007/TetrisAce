import pytest

from tetris_ai.evaluate import measure_game, summarize


class Idle:
    def act(self, frame, hidden=None):
        return 0, None


def test_idle_policies_receive_a_draw_and_no_presses():
    result = measure_game(Idle(), Idle(), seed=44, side=1, max_ticks=4, stride=2, delay=1)
    assert result["outcome"] == result["presses"] == result["pieces"] == 0
    assert result["ticks"] == 4
    assert result["side"] == 1


def test_summary_counts_draws_separately():
    games = [
        dict(seed=i, side=0, ticks=30, lines=i, pieces=i, presses=i, spins=0, outcome=o)
        for i, o in enumerate([1, 0, -1])
    ]
    summary = summarize(games)
    assert summary["win_rate"] == pytest.approx(1 / 3)
    assert summary["mean_match_score"] == 0.5
    assert summary["pieces_per_second"] == 1.0
