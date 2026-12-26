from tetris_ai.arena import Arena
from tetris_ai.opening_course import opening_target, target_key


def test_visible_next_changes_the_target_on_an_identical_empty_board():
    player = Arena(7, 100, solo=True)._players[0]
    player.queue[0], player.queue[1] = "L", "J"
    first = opening_target(player)
    player.queue[0], player.queue[1] = "T", "S"
    assert first != opening_target(player)


def test_opening_teacher_creates_lines_from_empty_boards_with_real_keys():
    for seed in (7903, 8701, 9912):
        board = Arena(seed, 240, solo=True)
        player = board._players[0]
        previous_piece = -1
        for _ in range(240):
            if player.pieces != previous_piece:
                target = opening_target(player)
                previous_piece = player.pieces
            board.step(target_key(player, target))
            if player.lines:
                break
        assert player.lines > 0


def test_target_one_column_away_requires_a_move_before_drop():
    from tetris_ai.arena import HARD, LEFT

    board = Arena(77, 60, solo=True)
    player = board._players[0]
    target = player.x - 1, player.rotation
    assert target_key(player, target) == LEFT
    board.step(LEFT)
    assert target_key(player, target) == HARD
