"""Step the original RGB controller and local Arena inside a browser worker."""

import json
from pathlib import Path

from .arena import _SHAPES, _TILES, HARD, HIDDEN, TICK_RATE, Arena
from .landing_policy import LandingPolicy
from .sprint_control import control

_PROFILE = Path(__file__).resolve().parents[1] / "profiles/classic/landing.json"
_CELLS = "." + "".join(_TILES) + "G"
# Number of visible previews and extra key-up ticks after each hard drop.
_LEVELS = {"easy": (0, 18), "normal": (2, 7), "expert": (2, 0)}


class _SprintPolicy(LandingPolicy):
    @staticmethod
    def serial_key(hidden, left, rotation):
        """Use the parallel scheduler from the 40-line motion trial."""
        kind = hidden.signature[1]
        return control("parallel", hidden, kind, left, rotation)


class _View:
    """Expose render state and count attack before cancellation at Arena's scoring hook."""

    def __init__(self, player):
        self.player = player
        self.attack = 0
        self._score = player.attack
        player.attack = self._count_attack

    def _count_attack(self, cleared, spin):
        rows = self._score(cleared, spin)
        self.attack += rows
        return rows

    def snapshot(self):
        p = self.player

        def cells(y):
            return [
                [p.x + dx, y + dy - HIDDEN]
                for dx, dy in _SHAPES[p.kind][p.rotation]
                if y + dy >= HIDDEN
            ]

        floor = p.y
        while not p.dead and p.fits(p.x, floor + 1, p.rotation):
            floor += 1
        return {
            "board": ["".join(_CELLS[c] for c in row) for row in p.board[HIDDEN:].tolist()],
            "kind": p.kind,
            "active": [] if p.dead else cells(p.y),
            "ghost": [] if p.dead else cells(floor),
            "next": list(p.queue)[:3],
            "hold": p.hold,
            "canHold": p.can_hold,
            "lines": p.lines,
            "pieces": p.pieces,
            "attack": self.attack,
            "pending": len(p.garbage),
        }


class Session:
    """One local game. The caller owns the clock and supplies 30 held-key masks per second."""

    def __init__(self, mode="sprint", seed=620000, level="normal"):
        if mode not in ("sprint", "duel") or level not in _LEVELS:
            raise ValueError("unknown game mode or AI level")
        if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("seed must be an unsigned 32-bit integer")
        solo = mode == "sprint"
        self._arena = Arena(seed, (90 if solo else 120) * TICK_RATE, solo=solo)
        self._views = [_View(p) for p in self._arena._players]
        config = json.loads(_PROFILE.read_bytes())
        previews, self._pause = _LEVELS["expert" if solo else level]
        policy = _SprintPolicy if solo else LandingPolicy
        self._policy = policy(config["weights"], config["update"], previews=previews)
        self._memory = None
        self._resume = self._pause
        self._status = "playing"

    def snapshot(self):
        """Return a fresh JSON-compatible value in visible, top-left board coordinates."""
        return {
            "tick": self._arena._ticks,
            "status": self._status,
            "players": [view.snapshot() for view in self._views],
        }

    def _keys(self):
        arena = self._arena
        if arena._ticks < self._resume:
            return 0
        # Keep the opponent's well and all simulator state out of the agent's input.
        frame = arena.observe(0 if arena.solo else 1)[:, :64]
        action, self._memory = self._policy.act(frame, self._memory)
        if action & HARD:
            self._resume = arena._ticks + 1 + self._pause
        return action

    def advance(self, keys=0):
        """Advance one tick. Only the human's left seat accepts keyboard input."""
        if self._status != "playing":
            return self.snapshot()
        arena = self._arena
        if arena.solo:
            arena.step(self._keys())
            player = arena._players[0]
            if player.lines >= 40:
                self._status = "complete"
            elif player.dead:
                self._status = "topout"
            elif arena._outcomes[0] is not None:
                self._status = "timeout"
        else:
            if type(keys) is not int or not 0 <= keys <= 255:
                raise ValueError("keys must be an eight-bit integer")
            arena.step(keys, self._keys())
            result = arena._outcomes[0]
            if result is not None:
                self._status = {-1: "loss", 0: "draw", 1: "win"}[result]
        return self.snapshot()
