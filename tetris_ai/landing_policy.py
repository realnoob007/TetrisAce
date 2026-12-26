"""Deterministic screen policy with a trainable linear value for candidate landings."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .arena import _PALETTE, _SHAPES, _TILES, CCW, CW, FLIP, HARD, LEFT, RIGHT
from .opening_course import _poses, landing_features


def select_landing(board, kind, preview, weights, allowed=None, root_bonus=None, *, scorer=None):
    """Rank straight drops with a fixed beam, optionally replacing the linear scorer."""
    boards = board[None]
    totals = np.zeros(1)
    origins = np.zeros(1, dtype=int)
    for depth, piece in enumerate((kind, *preview)):
        boards, features, legal = landing_features(boards, piece)
        if depth == 0 and allowed is not None:
            legal &= allowed
        n = len(_poses(piece)[0])
        immediate = features @ weights if scorer is None else scorer(features)
        if depth == 0 and root_bonus is not None:
            immediate += root_bonus
        totals = np.repeat(totals, n) + 0.75**depth * immediate
        totals[~legal] = -np.inf
        origins = np.arange(n) if depth == 0 else np.repeat(origins, n)
        best = np.argsort(-totals, kind="stable")[:5]
        boards, totals, origins = boards[best], totals[best], origins[best]
    return int(origins[0])


def _norm(shape):
    left, top = min(x for x, y in shape), min(y for x, y in shape)
    return tuple(sorted((x - left, y - top) for x, y in shape))


_COLORS = {tuple(rgb): i for i, rgb in enumerate(_PALETTE)}
_KINDS = tuple(_TILES)


@lru_cache(maxsize=1024)
def _cell_ids(row):
    return tuple(_COLORS.get(tuple(row[x : x + 3]), -1) for x in range(0, len(row), 3))


@lru_cache(maxsize=32)
def _preview_kind(patch):
    pixels = np.frombuffer(patch, np.uint8).reshape(-1, 3)
    for i, color in enumerate(_PALETTE[1:8]):
        if np.all(pixels == color, axis=1).any():
            return _KINDS[i]
    return None


def screen_pose(frame):
    cells = np.array([_cell_ids(row.tobytes()) for row in frame[2:62:3, 2:32:3]])
    if cells.min() < 0:
        return None
    active = np.argwhere(cells)
    if not len(active):
        return None
    top, col = active[0]
    color = cells[top, col]
    if color > 7:
        return None
    kind = _KINDS[color - 1]
    # In open space the active piece is the highest connected component. An
    # ambiguous stack or partial spawn is never used to authorize a hard drop.
    points, pending = {(col, top)}, [(col, top)]
    while pending and len(points) <= 4:
        x, y = pending.pop()
        for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= a < 10 and 0 <= b < 20 and cells[b, a] == color and (a, b) not in points:
                points.add((a, b))
                pending.append((a, b))
    if len(points) != 4:
        return None
    silhouette = _norm(points)
    r = next((r for r, shape in enumerate(_SHAPES[kind]) if _norm(shape) == silhouette), None)
    if r is None:
        return None
    for x, y in points:
        cells[y, x] = 0
    board = cells != 0
    if board[: top + 1].any():
        return None
    if any(y + 1 >= 20 or board[y + 1, x] for x, y in points):
        return None
    preview = tuple(_preview_kind(frame[y : y + 4, 51:59].tobytes()) for y in (10, 18))
    if None in preview:
        return None
    return board, kind, preview, min(x for x, y in points), r


@dataclass
class Feedback:
    signature: tuple
    left: int
    rotation: int
    previous_key: int = 0
    waiting: int = 0
    last_pose: tuple = ()
    drop_sent: bool = False


class LandingPolicy:
    solo = True
    observation = None
    decision_hz = 30

    def __init__(self, weights, update, *, previews=2):
        if type(previews) is not int or previews not in (0, 1, 2):
            raise ValueError("landing policy supports zero, one or two previews")
        self.previews = previews
        self.weights = np.asarray(weights, dtype=float)
        self.checkpoint_update = update

    def act(self, frame, hidden=None, deterministic=True):
        pose = screen_pose(frame)
        if pose is None:
            if hidden:
                hidden.previous_key = 0
            return 0, hidden
        board, kind, preview, left, rotation = pose
        sig = (board.tobytes(), kind, preview)
        if hidden is None or hidden.signature != sig:
            previous_key = hidden.previous_key if hidden else 0
            index = select_landing(board, kind, preview[: self.previews], self.weights)
            x, r = _poses(kind)[0][index]
            hidden = Feedback(sig, x + min(dx for dx, dy in _SHAPES[kind][r]), r, previous_key)
        return self.serial_key(hidden, left, rotation), hidden

    @staticmethod
    def serial_key(hidden, left, rotation):
        """Advance the original one-key-at-a-time feedback controller."""
        if hidden.drop_sent:
            key = 0
        elif hidden.waiting and hidden.last_pose == (left, rotation):
            hidden.waiting -= 1
            key = 0
        elif rotation != hidden.rotation:
            key = (0, CW, FLIP, CCW)[(hidden.rotation - rotation) % 4]
        elif left != hidden.left:
            key = LEFT if left > hidden.left else RIGHT
        else:
            key = HARD
        if key & hidden.previous_key:
            key = 0
        if key:
            hidden.last_pose = (left, rotation)
            hidden.drop_sent = key == HARD
            hidden.waiting = 4
        # A new piece can spawn aligned on the very next captured frame. Send
        # a key-up tick if the previous piece already held hard drop.
        hidden.previous_key = key
        return key
