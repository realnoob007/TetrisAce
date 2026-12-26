from tetris_ai.arena import Arena, read_spins


def test_single_half_turn_rotates_once_while_held():
    game = Arena(2)
    game.step(128, 0)
    game.step(128, 0)
    assert game._players[0].rotation == 2
    game.step(0, 0)
    game.step(128, 0)
    assert game._players[0].rotation == 0


def test_course_has_solvable_variants_without_training_move_labels():
    solved = set()
    for seed in range(32):
        for action in (8 | 32, 16 | 32):
            game = Arena(seed, scenario="tspin")
            game.step(action, 0)
            if read_spins(game.observe(0)) == 1:
                solved.add(action)
    assert solved == {8 | 32, 16 | 32}
