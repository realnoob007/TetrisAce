import numpy as np

from tetris_ai.arena import HARD, Arena
from tetris_ai.landing_policy import LandingPolicy, screen_pose


def test_stale_frames_never_repeat_a_hard_drop_and_obscured_frames_release():
    arena = Arena(601, 300, solo=True)
    policy = LandingPolicy([1.0] * 6, 0)
    memory = None
    for _ in range(30):
        frame = arena.observe(0)
        mask, memory = policy.act(frame, memory)
        if mask == HARD:
            break
        arena.step(mask)
    assert mask == HARD
    for stale in [frame, np.zeros_like(frame)] + [frame] * 12:
        mask, memory = policy.act(stale, memory)
        assert mask == 0


def test_connected_grounded_stack_is_not_used_as_active_piece():
    arena = Arena(608, 60, solo=True)
    player = arena._players[0]
    while player.descend():
        pass
    assert screen_pose(arena.observe(0)) is None


def test_policy_repeatedly_clears_with_only_rgb_and_without_exploration():
    board = Arena(10876, 300, solo=True)
    policy = LandingPolicy([1.0] * 6, 0)
    memory = None
    events = lines = 0
    for _ in range(300):
        key, memory = policy.act(board.observe(0), memory)
        board.step(key)
        new = board._players[0].lines
        events += int(new > lines)
        lines = new
    assert events >= 10
