"""Test the in-browser adapter through the values sent across the worker boundary."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from tetris_ai.arena import HARD, HIDDEN, HOLD, LEFT, SOFT, WIDTH
from tetris_ai.browser_session import Session


def test_sprint_matches_every_published_lock():
    path = Path(__file__).resolve().parents[1] / "docs/benchmarks/40l/motion.csv"
    with path.open(encoding="utf8") as stream:
        trial = next(
            r for r in csv.DictReader(stream) if r["seed"] == "620000" and r["condition"] == "parallel"
        )
    game = Session("sprint", int(trial["seed"]), "easy")
    trajectory = hashlib.sha256()
    pieces = 0
    for _ in range(int(trial["ticks"])):
        # Human controls have no effect in watch mode.
        state = game.advance(HARD | HOLD)
        player = state["players"][0]
        if player["pieces"] != pieces:
            pieces += 1
            # Hidden rows remain empty on this stream. Recreate the original uint8 encoding.
            trajectory.update(bytes(HIDDEN * WIDTH))
            trajectory.update(bytes(".IJLOSTZG".index(c) for row in player["board"] for c in row))
    assert state["status"] == "complete"
    assert state["tick"] == int(trial["ticks"])
    assert player["lines"] == int(trial["lines"])
    assert pieces == int(trial["pieces"])
    assert trajectory.hexdigest() == trial["trajectory"]
    assert game.advance() == state


def test_duel_controls_are_local_and_hold_requires_a_lock_to_rearm():
    game = Session("duel", 640016, "normal")
    initial = game.snapshot()
    left, right = initial["players"]
    assert left == right and len(left["next"]) == 3
    held, rival = game.advance(HOLD)["players"]
    assert held["hold"] == left["kind"] and held["kind"] == left["next"][0]
    assert not held["canHold"] and rival == right
    moved = game.advance(LEFT | SOFT)["players"][0]
    assert moved["active"] == [[x - 1, y + 1] for x, y in held["active"]]
    assert game.advance(HOLD)["players"][0]["hold"] == held["hold"]
    locked = game.advance(HARD)["players"][0]
    assert locked["canHold"] and locked["pieces"] == 1
    assert all(locked["board"][y][x] == held["kind"] for x, y in moved["ghost"])
    assert game.advance(HARD)["players"][0]["pieces"] == 1
    assert left["board"] == ["." * 10] * 20


@pytest.mark.parametrize("level,low,high", [("easy", 10, 15), ("normal", 20, 28), ("expert", 40, 70)])
def test_duel_pace_and_json(level, low, high):
    game = Session("duel", 620000, level)
    for _ in range(300):
        state = game.advance()
    assert low <= state["players"][1]["pieces"] <= high
    assert json.loads(json.dumps(state)) == state


def test_attack_pending_and_garbage_are_live_arena_state():
    game = Session("duel", 640016, "expert")
    for _ in range(300):
        human, ai = game.advance()["players"]
        if human["pending"]:
            break
    assert human["pending"] == ai["attack"] > 0
    risen = game.advance(HARD)["players"][0]
    assert not risen["pending"] and risen["board"][-1].count("G") == 9


def test_duel_freezes_on_topout_and_rejects_invalid_masks_before_stepping():
    game = Session("duel", 620000, "expert")
    with pytest.raises(ValueError):
        game.advance(256)
    assert game.snapshot()["tick"] == 0
    for tick in range(100):
        state = game.advance(0 if tick % 2 else HARD)
        if state["status"] != "playing":
            break
    assert state["status"] == "loss"
    assert state["players"][0]["active"] == state["players"][0]["ghost"] == []
    assert game.advance() == state


@pytest.mark.parametrize("args", [("unknown", 0, "normal"), ("duel", -1, "easy"), ("duel", 0, "bad")])
def test_invalid_session(args):
    with pytest.raises(ValueError):
        Session(*args)
