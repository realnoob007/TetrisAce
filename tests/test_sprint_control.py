"""Fix the target, vary only the way the local arena receives key presses."""

import numpy as np
import pytest

from tetris_ai.arena import _SHAPES, CCW, CW, FLIP, HARD, LEFT, RIGHT, Arena
from tetris_ai.landing_policy import Feedback, LandingPolicy, screen_pose
from tetris_ai.opening_course import _poses, landing_features
from tetris_ai.sprint_control import control


def _execute(mode, kind, target, prior):
    arena = Arena(5, solo=True)
    player = arena._players[0]
    player.spawn(kind)
    player.previous_keys = prior
    player.direction = int(bool(prior & RIGHT)) - int(bool(prior & LEFT))
    serial = LandingPolicy([1.0] * 6, 0)
    x, r = target
    target_left = x + min(dx for dx, _ in _SHAPES[kind][r])
    board, _, preview, *_ = screen_pose(arena.observe(0))
    signature = (board.tobytes(), kind, preview)
    feedback = Feedback(signature, target_left, r, prior)
    presses = 0
    for tick in range(1, 16):
        frame = arena.observe(0)
        _, _, _, left, rotation = screen_pose(frame)
        if mode == "serial":
            key, feedback = serial.act(frame, feedback)
        else:
            key = control(mode, feedback, kind, left, rotation)
        assert not key & prior
        assert feedback.previous_key == key
        if key & HARD and mode != "batch":
            assert (left, rotation) == (target_left, r)
        presses += key.bit_count()
        arena.step(key)
        if key & HARD:
            assert player.pieces == 1 and feedback.drop_sent
            if mode != "serial":
                assert control(mode, feedback, kind, left, rotation) == 0
            return tick, presses, player.board[-20:] != 0
        prior = key
    pytest.fail(f"stalled for {kind=} {target=} {mode=}")


@pytest.mark.parametrize("prior", [0, HARD, HARD | LEFT | CW, HARD | RIGHT | CCW, HARD | FLIP])
def test_all_straight_drop_targets_preserve_placement_and_press_count(prior):
    times = []
    for kind in _SHAPES:
        expected, _, _ = landing_features(np.zeros((1, 20, 10), dtype=bool), kind)
        for target, board in zip(_poses(kind)[0], expected, strict=True):
            x, r = target
            ticks = []
            for mode in ("serial", "parallel", "batch"):
                elapsed, presses, result = _execute(mode, kind, target, prior)
                np.testing.assert_array_equal(result, board)
                assert presses == abs(x - 3) + int(r != 0) + 1
                ticks.append(elapsed)
            times.append(ticks)
    serial, parallel, batch = np.sum(times, axis=0)
    assert batch < parallel < serial


def test_batch_requires_clear_spawn_region_and_respects_stale_frames():
    hidden = Feedback((bytes(200),), 5, 1)
    assert control("batch", hidden, "T", 3, 0) == RIGHT | CW | HARD
    for signature in [(), (b"",), (b"\x01" + bytes(199),)]:
        hidden = Feedback(signature, 5, 1)
        assert control("batch", hidden, "T", 3, 0) == RIGHT | CW
        assert control("batch", hidden, "T", 3, 0) == 0
        assert control("batch", hidden, "T", 5, 1) == HARD
    with pytest.raises(ValueError, match="parallel"):
        control("typo", hidden, "T", 3, 0)
