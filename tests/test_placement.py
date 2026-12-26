import numpy as np
import pytest

from tetris_ai.arena import HARD
from tetris_ai.learning import Policy
from tetris_ai.selfplay import Matches


@pytest.mark.parametrize("outcome", [-1, 0, 1])
def test_terminal_without_a_lock_pays_zero(outcome):
    matches = Matches(Policy(), 1, 1, 7, 1, 0)
    with matches.arenas:
        side = matches.matches[0].side
        arena = matches.arenas.local.arenas[0]
        if outcome:
            arena._players[side if outcome < 0 else 1 - side].dead = True
        reward, done, results, _ = matches.advance(matches.frames(), [0], [0], 1.0, 0.2)
        assert done == [True] and results == [outcome]
        assert reward == [0.0]


def test_bottom_fill_and_sealed_holes():
    from tetris_ai.placement import board_value

    empty = np.zeros((20, 10), dtype=bool)
    low = empty.copy()
    low[-1, :4] = True
    covered = empty.copy()
    covered[-2, :4] = True
    assert board_value(low, ("I", "O")) > board_value(empty, ("I", "O"))
    assert board_value(covered, ("I", "O")) < board_value(empty, ("I", "O"))


def test_preview_handles_a_well_and_successive_clears():
    from tetris_ai.placement import future_fill

    board = np.ones((20, 10), dtype=bool)
    board[:-4] = False
    board[:, -1] = False
    assert future_fill(board, ("I", "O")) > future_fill(board, ("O", "O"))
    assert future_fill(board, ("O", "I")) > future_fill(board, ("O", "O"))


@pytest.mark.parametrize("workers", [0, 1])
def test_lock_geometry_reaches_training_reward(workers):
    matches = Matches(Policy(), 1, 10, 2, 1, workers)
    with matches.arenas:
        action = matches.action_masks.index(HARD)
        reward, _, _, metrics = matches.advance(matches.frames(), [action], [0], 1.0, 0.0)
        assert metrics["placement_reward"] == pytest.approx(reward[0])
        assert 0 < reward[0] <= 0.18


def test_clear_outweighs_geometry_even_on_final_tick():
    matches = Matches(Policy(), 1, 1, 2, 1, 0)
    with matches.arenas:
        player = matches.arenas.local.arenas[0]._players[matches.matches[0].side]
        player.spawn("I")
        player.board[-1] = 8
        player.board[-1, 3:7] = 0
        matches.arenas._update("observe", {0: None})
        reward, done, _, metrics = matches.advance(
            matches.frames(), [matches.action_masks.index(HARD)], [0], 1.0, 0.0
        )
        assert done == [True]
        assert metrics["lines"] == 1
        assert reward[0] == pytest.approx(1 + metrics["placement_reward"])
        assert reward[0] >= 0.82


def test_almost_complete_row_gets_larger_increment():
    from tetris_ai.placement import board_value

    board = np.zeros((20, 10), dtype=bool)

    def value(n):
        board[-1] = np.arange(10) < n
        return board_value(board, ("O", "I"))

    assert value(9) - value(5) > value(4) - value(0)


def test_action_credit_reverses_and_settles_exactly_once():
    from tetris_ai.arena import LEFT, RIGHT

    def play(keys):
        matches = Matches(Policy(), 1, 20, 2, 1, 0)
        scores = []
        with matches.arenas:
            player = matches.arenas.local.arenas[0]._players[matches.matches[0].side]
            player.spawn("I")
            player.board[-1] = 8
            player.board[-1, 4:8] = 0
            matches.arenas._update("observe", {0: None})
            for mask in keys:
                rewards, _, _, _ = matches.advance(
                    matches.frames(), [matches.action_masks.index(mask)], [0], 1.0, 0.0
                )
                scores.append(rewards[0])
        return scores

    there, still, back = play([RIGHT, 0, LEFT])
    assert there > 0 and still == 0 and back == pytest.approx(-there)
    assert sum(play([RIGHT, HARD])) == pytest.approx(sum(play([RIGHT | HARD])))


def test_horizontal_i_covering_three_bottom_rows_costs_more_than_one_line():
    from tetris_ai.arena import HIDDEN, Arena

    arena = Arena(3)
    player = arena._players[0]
    player.spawn("I")
    player.x = 5
    player.board[-3:, 5] = 8
    player.board[-3, 4] = 8
    player.board[-1, :2] = 8
    arena.step(HARD, 0, scoring_side=0)
    assert player.placement_reward < -1.0
    assert player.board[HIDDEN:][-4, 5:9].all()


def test_resume_mid_piece_keeps_outstanding_key_credit():
    from tetris_ai.arena import CW, HOLD, LEFT, RIGHT

    args = (Policy(), 1, 120, 2, 1, 0)
    initial, restored = Matches(*args), Matches(*args)

    def step(matches, mask):
        return matches.advance(matches.frames(), [matches.action_masks.index(mask)], [0], 1.0, 0.0)[0][
            0
        ]

    with initial.arenas, restored.arenas:
        for mask in [HARD, 0, HOLD, RIGHT, CW, LEFT, 0, RIGHT]:
            step(initial, mask)
            if initial.matches[0].action_credit != 0:
                break
        credit = initial.matches[0].action_credit
        assert credit != 0
        restored.restore(initial.state())
        assert restored.matches[0].action_credit == credit
        for mask in [0, CW, HARD]:
            assert step(initial, mask) == pytest.approx(step(restored, mask))
        assert restored.matches[0].action_credit == 0


def test_piece_that_cannot_enter_the_well_can_start_a_new_row():
    from tetris_ai.arena import Arena
    from tetris_ai.placement import projected_score

    def score(kind, x, rotation=0):
        arena = Arena(5)
        player = arena._players[0]
        player.board[-10:] = 8
        player.board[-10:, 6] = 0
        player.spawn(kind)
        player.x, player.rotation = x, rotation
        player.queue[0], player.queue[1] = "I", "O"
        expected = projected_score(player.board, player.pose(), {})
        arena.step(HARD, 0, scoring_side=0)
        assert expected == pytest.approx(player.placement_reward + player.lines)
        return expected

    assert score("O", 0) > 0.035
    assert score("O", 4) < 0
    assert score("I", 4, 1) > score("I", 0)


def test_lower_row_with_side_entry_stays_the_target_until_entry_is_blocked():
    from tetris_ai.arena import HEIGHT, WIDTH
    from tetris_ai.placement import landings, lowest_reachable_row

    board = np.zeros((HEIGHT, WIDTH), dtype=bool)
    board[-4, 2:] = True
    board[-1, :2] = True
    assert landings(board[None], "O")[0].max() == HEIGHT - 2
    assert lowest_reachable_row(board.tobytes(), "O") == HEIGHT - 1
    board[-4, 1] = True
    assert lowest_reachable_row(board.tobytes(), "O") == HEIGHT - 5


def test_raising_a_central_tower_costs_more_than_filling_a_low_shoulder():
    from tetris_ai.placement import board_components, placement_delta

    board = np.zeros((20, 10), bool)
    board[-3:, :] = True
    board[-3:, 9] = False
    board[-11:, 4:6] = True
    low, tall = board.copy(), board.copy()
    low[-5:-3, 1:3] = True
    tall[-13:-11, 4:6] = True

    def value(b):
        return board_components(b, ("I", "S"))

    assert placement_delta(value(board), value(tall)) < -0.15
    assert placement_delta(value(board), value(low)) > 0
    # A nine-column plateau around an I well gets no tower surcharge.
    well = np.zeros_like(board)
    well[-8:, :9] = True
    assert value(well)[1] == pytest.approx(0)
