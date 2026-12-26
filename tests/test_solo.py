import numpy as np
import pytest
import torch

from tetris_ai.arena import HARD, read_hud, read_pieces
from tetris_ai.vector import ArenaBatch


@pytest.mark.parametrize("workers", [0, 2])
def test_solo_boards_step_and_reset_independently(workers):
    with ArenaBatch([17, 23], 3, workers, solo=True) as batch:
        assert batch.frames().shape == (1, 2, 64, 64, 3)
        if not workers:
            assert all(len(a._players) == 1 for a in batch.local.arenas.values())
        frames = batch.step_solo([HARD, 0])
        assert [read_pieces(f) for f in frames[0]] == [1, 0]
        other = frames[0, 1].copy()
        batch.reset_at({0: 31})
        np.testing.assert_array_equal(other, batch.frames()[0, 1])
        batch.step_solo([0, 0])
        last = batch.step_solo([0, 0])[0]
        assert read_hud(last[0])[1] is None and read_hud(last[1])[1] is not None


def test_solo_conversion_and_exact_resume(tmp_path):
    from tetris_ai.train import main

    old, first, uninterrupted = [str(tmp_path / n) for n in ("pair.pt", "solo.pt", "direct.pt")]
    main(["--device", "cpu", "--envs", "2", "--horizon", "4", "--updates", "1", "--output", old])
    options = ["--resume", old, "--solo", "--envs", "4", "--horizon", "2"]
    main(options + ["--updates", "2", "--output", uninterrupted])
    main(options + ["--updates", "1", "--output", first])
    main(["--resume", first, "--updates", "1"])
    actual = torch.load(first, weights_only=True)
    expected = torch.load(uninterrupted, weights_only=True)
    assert actual["update"] == 3 and actual["lifetime"]["steps"] == 24
    assert len(actual["matches"]["boards"]) == 4 and "league" not in actual["matches"]
    for name, value in expected["policy"].items():
        torch.testing.assert_close(actual["policy"][name], value, atol=0, rtol=0)


def test_reversible_keys_cannot_earn_discounted_return():
    from tetris_ai.arena import LEFT, RIGHT
    from tetris_ai.learning import Policy
    from tetris_ai.selfplay import Matches

    gamma = 0.995
    boards = Matches(Policy(), 1, 40, 2, 1, 0, solo=True, reward_discount=gamma)
    with boards.arenas:
        p = boards.arenas.local.arenas[0]._players[0]
        p.spawn("I")
        p.board[-1] = 8
        p.board[-1, 4:8] = 0
        boards.arenas._update("observe", {0: None})
        total = 0.0
        for t, mask in enumerate([RIGHT, 0, LEFT]):
            rewards, _, _, _ = boards.advance(
                boards.frames(), [boards.action_masks.index(mask)], None, 1.0, 0.0
            )
            if t == 0:
                assert rewards[0] > 1.0
            total += gamma**t * rewards[0]
        assert total == pytest.approx(0, abs=1e-12)


def test_verified_next_tuck_gets_relief_only_if_entrance_is_open():
    from tetris_ai.placement import HOLE_WEIGHTS, board_components

    board = np.zeros((20, 10), dtype=bool)
    board[-4, 2:] = True
    board[-1, :2] = True
    for open_path in (True, False):
        if not open_path:
            board[-4, 1] = True
        covered = np.maximum.accumulate(board, axis=0) & ~board
        ordinary = HOLE_WEIGHTS @ (0.15 * covered.sum(axis=1) + 0.08 * covered.any(axis=1))
        actual = board_components(board, ("O", "I"))[1]
        if open_path:
            assert 0.1 < ordinary - actual <= 0.2 + 1e-10
        else:
            assert actual == pytest.approx(ordinary)
