"""Replay seed 620075, preserving the distinction between a wrong and an absent plan."""

import csv
import hashlib

import numpy as np

from tetris_ai.arena import _PALETTE, _TILES, CW, HARD, HIDDEN, RIGHT, Arena
from tetris_ai.landing_policy import screen_pose
from tetris_ai.sprint_trials import CAP, DATA, Planner, condition, placement_matches


def test_d1_ground_contact_stalls_before_target_column():
    """I touches an O on tick 552 and locks off target on 565. Z and L have no plan."""
    with (DATA / "depth.csv").open(encoding="utf8", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["seed"] == "620075" and r["condition"] == "d1")
    arena = Arena(620075, solo=True, max_ticks=CAP)
    player = arena._players[0]
    planner = Planner(condition("d1"))
    path = hashlib.sha256()
    rejected, failures = [], []
    plans = 0
    for tick in range(1, CAP + 1):
        frame = arena.observe(0)
        pose = screen_pose(frame)
        if pose is None:
            rejected.append(tick)
        old_state = planner.state
        keys = planner.act(pose)
        plans += int(planner.state is not old_state)
        if 548 <= tick <= 551:
            assert (planner.state.left, planner.state.rotation) == (9, 1)
            assert keys == (CW, RIGHT, 0, RIGHT)[tick - 548]
        if tick == 552:
            assert pose is None and player.kind == "I"
            assert not player.fits(player.x, player.y + 1, player.rotation)
            assert player.board[HIDDEN + 4, 7] == _TILES["O"]
            # Remove only the supporting O cell in a diagnostic copy. The controller
            # always receives the original RGB observation, including the contact.
            probe = frame.copy()
            probe[14:17, 23:26] = _PALETTE[0]
            _, kind, _, left, rotation = screen_pose(probe)
            assert (kind, left, rotation) == ("I", 7, 1)
        if tick >= 552:
            assert keys == 0
        count, kind = player.pieces, player.kind
        arena.step(keys)
        if player.pieces != count:
            path.update(player.board.tobytes())
            if tick == 547:
                assert (player.pieces, player.lines) == (100, 28)
                assert len(player.board) - np.flatnonzero(player.board.any(axis=1))[0] == 16
            if not placement_matches(planner.target, player):
                reason = "no plan" if planner.target is None else "mismatch"
                failures.append((tick, player.pieces, kind, reason))
                assert not keys & HARD
            # A fresh target belongs to exactly one piece, even after a natural lock.
            planner.target = None
        if player.dead or player.lines >= 40:
            break
    assert rejected == list(range(552, 654))
    assert failures == [
        (565, 101, "I", "mismatch"),
        (624, 102, "Z", "no plan"),
        (653, 103, "L", "no plan"),
    ]
    assert player.dead and row["outcome"] == "topout"
    assert (tick, player.pieces, player.lines, plans) == (653, 103, 28, 101)
    assert len(failures) == int(row["errors"]) == int(row["natural"])
    assert path.hexdigest() == row["trajectory"]
