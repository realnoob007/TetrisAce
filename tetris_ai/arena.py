"""Deterministic, simultaneous two-player falling blocks with RGB observations.

One tick is 1/30 second. Pass the keys held on that tick to Arena.step.
Rotations, hold, and hard drop fire on keydown. Both wells, the active piece,
three previews, hold, pending garbage, and local scores appear on screen.

Normal singles/doubles/triples/quads send 0/1/2/4 garbage rows. A T-spin
requires a final successful rotation and three blocked corners around the
pivot, counting walls and floor. All qualifying spins use full-spin values
of 2/4/6 for one/two/three lines. A quad or spin clear following another
difficult clear adds one row. Empty locks preserve this back-to-back chain.
Consecutive clearing locks add 0,0,1,1,2,2,3,3,4,4,... rows. An empty lock
resets that combo. Perfect clears have no additional bonus.
"""

import random
from collections import deque
from functools import lru_cache

import numpy as np

TICK_RATE = 30
GRAVITY_TICKS = 15
LOCK_TICKS = 15
LOCK_RESETS = 15
DAS_TICKS = 5
REPEAT_TICKS = 2
LEFT, RIGHT, SOFT, CW, CCW, HARD, HOLD = (1 << i for i in range(7))
FLIP = 128
WIDTH, HEIGHT, HIDDEN = 10, 20, 2

_SPAWN = {
    "I": ((0, 1), (1, 1), (2, 1), (3, 1)),
    "J": ((0, 0), (0, 1), (1, 1), (2, 1)),
    "L": ((2, 0), (0, 1), (1, 1), (2, 1)),
    "O": ((1, 0), (2, 0), (1, 1), (2, 1)),
    "S": ((1, 0), (2, 0), (0, 1), (1, 1)),
    "T": ((1, 0), (0, 1), (1, 1), (2, 1)),
    "Z": ((0, 0), (1, 0), (1, 1), (2, 1)),
}
_TILES = {kind: index for index, kind in enumerate(_SPAWN, start=1)}


def _rotations(kind, cells):
    states = []
    for _ in range(4):
        states.append(cells)
        if kind != "O":
            diameter = 3 if kind == "I" else 2
            cells = tuple((diameter - y, x) for x, y in cells)
    return tuple(states)


_SHAPES = {kind: _rotations(kind, cells) for kind, cells in _SPAWN.items()}

# SRS offsets in board coordinates (positive y points down).
_J_RIGHT = ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2))
_J_FROM_RIGHT = ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2))
_J_LEFT = ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2))
_J_FROM_LEFT = ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2))
_NORMAL_KICKS = {
    (0, 1): _J_RIGHT,
    (2, 1): _J_RIGHT,
    (1, 0): _J_FROM_RIGHT,
    (1, 2): _J_FROM_RIGHT,
    (0, 3): _J_LEFT,
    (2, 3): _J_LEFT,
    (3, 0): _J_FROM_LEFT,
    (3, 2): _J_FROM_LEFT,
}
_I_A = ((0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2))
_I_B = ((0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2))
_I_C = ((0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1))
_I_D = ((0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1))
_I_KICKS = {
    (0, 1): _I_A,
    (3, 2): _I_A,
    (1, 0): _I_B,
    (2, 3): _I_B,
    (1, 2): _I_C,
    (0, 3): _I_C,
    (2, 1): _I_D,
    (3, 0): _I_D,
}

# Local 180° kick candidates, indexed by the starting orientation, y down.
_HALF_KICKS = (
    ((0, 0), (0, -1), (1, -1), (-1, -1), (1, 0), (-1, 0)),
    ((0, 0), (1, 0), (1, -2), (1, -1), (0, -2), (0, -1)),
    ((0, 0), (0, 1), (-1, 1), (1, 1), (-1, 0), (1, 0)),
    ((0, 0), (-1, 0), (-1, -2), (-1, -1), (0, -2), (0, -1)),
)


def rotation_kicks(kind, rotation, direction):
    if direction == 2:
        offsets = _HALF_KICKS[rotation]
        return offsets[:2] if kind == "I" else offsets
    kicks = _I_KICKS if kind == "I" else _NORMAL_KICKS
    return kicks[rotation, (rotation + direction) % 4]


class _Player:
    instant_soft_drop = False
    preview_count = 3

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.garbage_rng = random.Random(seed ^ 0xA750AE)
        self.board = np.zeros((HIDDEN + HEIGHT, WIDTH), dtype=np.uint8)
        self.queue = deque()
        self.garbage = deque()
        self.hold = None
        self.can_hold = True
        self.lines = self.pieces = self.spins = 0
        self.clear_streak = 0
        self.back_to_back = False
        self.previous_keys = self.direction = self.direction_ticks = 0
        self.dead = False
        self.score_placement = False
        self.placement_reward = 0.0
        self.projections = {}
        self.spawn(self.draw())

    def draw(self):
        if len(self.queue) <= self.preview_count:
            bag = list(_SPAWN)
            self.rng.shuffle(bag)
            self.queue.extend(bag)
        return self.queue.popleft()

    def spawn(self, kind):
        self.kind = kind
        self.x, self.y, self.rotation = 3, HIDDEN, 0
        self.last_move_rotation = False
        self.gravity = self.lock_time = self.resets = 0
        self.dead = self.dead or not self.fits(self.x, self.y, 0)

    def fits(self, x, y, rotation):
        for dx, dy in _SHAPES[self.kind][rotation]:
            col, row = x + dx, y + dy
            if not (0 <= col < WIDTH and 0 <= row < HIDDEN + HEIGHT):
                return False
            if self.board[row, col]:
                return False
        return True

    def place(self, x, y, rotation):
        if not self.fits(x, y, rotation):
            return False
        if self.resets < LOCK_RESETS and not self.fits(self.x, self.y + 1, self.rotation):
            self.lock_time = 0
            self.resets += 1
        self.last_move_rotation = rotation != self.rotation
        self.x, self.y, self.rotation = x, y, rotation
        return True

    def descend(self):
        if not self.fits(self.x, self.y + 1, self.rotation):
            return False
        self.y += 1
        self.last_move_rotation = False
        return True

    def rotate(self, direction):
        target = (self.rotation + direction) % 4
        for dx, dy in rotation_kicks(self.kind, self.rotation, direction):
            if self.place(self.x + dx, self.y + dy, target):
                return

    def horizontal(self, keys):
        direction = int(bool(keys & RIGHT)) - int(bool(keys & LEFT))
        if direction != self.direction:
            self.direction, self.direction_ticks = direction, 0
        if direction:
            elapsed = self.direction_ticks
            if elapsed == 0 or (elapsed >= DAS_TICKS and (elapsed - DAS_TICKS) % REPEAT_TICKS == 0):
                self.place(self.x + direction, self.y, self.rotation)
            self.direction_ticks += 1

    def is_t_spin(self):
        if self.kind != "T" or not self.last_move_rotation:
            return False
        blocked = 0
        for row in (self.y, self.y + 2):
            for col in (self.x, self.x + 2):
                if not (0 <= row < len(self.board) and 0 <= col < WIDTH) or self.board[row, col]:
                    blocked += 1
        return blocked >= 3

    def attack(self, cleared, spin):
        if not cleared:
            self.clear_streak = 0
            return 0
        difficult = cleared == 4 or spin
        base = 2 * cleared if spin else (0, 0, 1, 2, 4)[cleared]
        bonus = int(difficult and self.back_to_back) + min(4, self.clear_streak // 2)
        self.back_to_back = difficult
        self.clear_streak += 1
        return base + bonus

    def lock(self):
        if self.score_placement:
            from .placement import board_components, placement_delta, target_for_piece

            preview = self.queue[0], self.queue[1]
            target = target_for_piece(self.board, self.kind, self.projections)
            before = board_components(self.board[HIDDEN:], preview, target)
        spin = self.is_t_spin()
        for dx, dy in _SHAPES[self.kind][self.rotation]:
            self.board[self.y + dy, self.x + dx] = _TILES[self.kind]
        full = np.all(self.board, axis=1)
        cleared = int(full.sum())
        if cleared:
            self.board[cleared:] = self.board[~full]
            self.board[:cleared] = 0
        self.pieces += 1
        self.lines += cleared
        self.spins += int(spin and cleared > 0)
        if self.score_placement:
            # Use the same visible NEXT pair and exclude subsequent garbage intake.
            self.placement_reward = placement_delta(
                before, board_components(self.board[HIDDEN:], preview, target)
            )
        self.projections.clear()
        return cleared, self.attack(cleared, spin)

    def pose(self):
        return self.kind, self.x, self.rotation, (self.queue[0], self.queue[1]), self.y

    def tick(self, keys):
        """Return (lines, attack) at lock, otherwise None."""
        pressed = keys & ~self.previous_keys
        self.previous_keys = keys
        if pressed & HOLD and self.can_hold:
            previous = self.hold
            self.hold = self.kind
            self.can_hold = False
            self.spawn(previous or self.draw())
            if self.dead:
                return None
        self.horizontal(keys)
        rotation = int(bool(pressed & CW)) - int(bool(pressed & CCW))
        if pressed & FLIP:
            self.rotate(2)
        elif rotation:
            self.rotate(rotation)
        if pressed & HARD or (keys & SOFT and self.instant_soft_drop):
            while self.descend():
                pass
        if pressed & HARD:
            return self.lock()
        self.gravity += 1
        if keys & SOFT or self.gravity >= GRAVITY_TICKS:
            self.gravity = 0
            if not (keys & SOFT and self.instant_soft_drop):
                self.descend()
        if not self.fits(self.x, self.y + 1, self.rotation):
            self.lock_time += 1
            if self.lock_time >= LOCK_TICKS:
                return self.lock()
        return None

    def receive(self, count):
        if count:
            hole = self.garbage_rng.randrange(WIDTH)
            self.garbage.extend([hole] * count)

    def finish_lock(self, cleared):
        if not cleared and self.garbage:
            count = min(len(self.garbage), len(self.board))
            if len(self.garbage) > count or self.board[:count].any():
                self.dead = True
            self.board[:-count] = self.board[count:]
            self.board[-count:] = 8
            for row in range(-count, 0):
                self.board[row, self.garbage.popleft()] = 0
        self.can_hold = True
        self.spawn(self.draw())


class Arena:
    def __init__(self, seed: int, max_ticks: int = 3600, scenario: str = "opening", *, solo=False):
        if max_ticks < 1:
            raise ValueError("max_ticks must be positive")
        if scenario not in ("opening", "danger", "garbage", "practice", "tspin"):
            raise ValueError("unknown opening scenario")
        self.solo = solo
        self._players = tuple(_Player(int(seed)) for _ in range(1 if solo else 2))
        if scenario == "danger":
            # Seed the same high stack for both players. Leave a continuous
            # well so a player can immediately begin clearing out of danger.
            rng = random.Random(int(seed) ^ 0x5EED)
            hole = rng.randrange(WIDTH)
            for col in range(WIDTH):
                if col != hole:
                    height = rng.randrange(13, 17)
                    for player in self._players:
                        player.board[-height:, col] = 8
        elif scenario == "garbage":
            for player in self._players:
                player.receive(4)
                player.receive(2)
        elif scenario == "tspin":
            rng = random.Random(int(seed) ^ 0x5A17)
            left = rng.randrange(2, 7)
            mirror = rng.choice((False, True))
            high = rng.choice((0, 0, 2, 5))
            rows = rng.randint(1, 3)
            for player in self._players:
                player.spawn("T")
                player.board[16, left] = 8
                player.board[18:21] = 8
                player.board[18:21, left] = 0
                player.board[19, left + 1] = 0
                player.board[18 : 21 - rows, 0] = 0
                player.board[21, left] = 8
                player.x, player.y = left, 16 - high
                if mirror:
                    player.board = player.board[:, ::-1].copy()
                    player.x = WIDTH - 3 - left
        elif scenario == "practice":
            # Independent of the bag: a few central columns are missing from
            # otherwise full bottom rows. Both seats receive identical geometry.
            rng = random.Random(int(seed) ^ 0xF100)
            width = rng.randint(1, 4)
            left = (WIDTH - width) // 2 + rng.randint(-1, 1)
            height = rng.randint(1, 3)
            for player in self._players:
                player.board[-height:] = 8
                player.board[-height:, left : left + width] = 0
        self._max_ticks = max_ticks
        self._ticks = 0
        self._outcomes = (None,) * len(self._players)

    def step(self, action0: int, action1=None, scoring_side=None) -> None:
        if self._outcomes[0] is not None:
            return
        if self.solo != (action1 is None):
            raise ValueError("supply one action for each active board")
        actions = (action0,) if self.solo else (action0, action1)
        if any(a < 0 or a > 255 for a in actions):
            raise ValueError("actions must be eight-bit key masks")
        for side, player in enumerate(self._players):
            player.score_placement = side == scoring_side
            player.placement_reward = 0.0
            player.placement_settled = False
        if scoring_side is not None:
            learner = self._players[scoring_side]
            old_pose = learner.pose()
            could_hold = learner.can_hold
        locks = [p.tick(a) for p, a in zip(self._players, actions)]
        if not self.solo:
            attacks = [lock[1] if lock is not None else 0 for lock in locks]
            for i, player in enumerate(self._players):
                while player.garbage and attacks[i]:
                    player.garbage.popleft()
                    attacks[i] -= 1
            net = attacks[0] - attacks[1]
            self._players[0].receive(max(0, -net))
            self._players[1].receive(max(0, net))
        for player, lock in zip(self._players, locks):
            if lock is not None:
                player.finish_lock(lock[0])
        self._ticks += 1
        if any(p.dead for p in self._players) or self._ticks >= self._max_ticks:
            if self.solo:
                self._outcomes = (0,)
            else:
                result = int(self._players[1].dead) - int(self._players[0].dead)
                self._outcomes = (result, -result)
        if scoring_side is not None:
            learner.placement_settled = locks[scoring_side] is not None or self._outcomes[0] is not None
            if not learner.placement_settled:
                new_pose = learner.pose()
                if old_pose[:-1] != new_pose[:-1] or could_hold != learner.can_hold:
                    from .placement import projected_score

                    learner.placement_reward = projected_score(
                        learner.board, new_pose, learner.projections
                    ) - projected_score(learner.board, old_pose, learner.projections)

    def observe(self, side: int) -> np.ndarray:
        if not 0 <= side < len(self._players):
            raise ValueError("side must be 0 or 1")
        own = self._players[side]
        frame = (_SOLO_BACKDROP if self.solo else _BACKDROP).copy()
        _draw_board(frame, 2, own)
        if not self.solo:
            _draw_board(frame, 64, self._players[1 - side])
        if own.hold:
            _preview(frame, 36, 10, own.hold, enabled=own.can_hold)
        for i in range(3):
            _preview(frame, 51, 10 + 8 * i, own.queue[i])
        pending = min(len(own.garbage), 24)
        frame[34:36, 36 : 36 + pending] = (255, 100, 85)
        _draw_text(frame, 40, 39, f"{min(99999, own.lines):05d}")
        _draw_text(frame, 40, 47, f"{min(99999, own.pieces):05d}")
        _draw_text(frame, 36, 27, f"{min(999, own.spins):03d}")
        outcome = self._outcomes[side]
        _draw_text(frame, 36, 56, "END" if self.solo and outcome is not None else _STATUS[outcome])
        return frame


_PALETTE = np.array(
    [
        (13, 20, 32),
        (57, 212, 230),
        (89, 128, 241),
        (255, 167, 69),
        (255, 220, 88),
        (102, 213, 136),
        (195, 118, 233),
        (247, 98, 114),
        (126, 137, 150),
    ],
    dtype=np.uint8,
)


def _draw_board(frame, left, player):
    cells = player.board[HIDDEN:].copy()
    if not player.dead:
        for dx, dy in _SHAPES[player.kind][player.rotation]:
            row = player.y + dy - HIDDEN
            if row >= 0:
                cells[row, player.x + dx] = _TILES[player.kind]
    colors = _PALETTE[cells]
    # The 3x3 tile matrix fills the well and carries a darker pixel edge.
    well = frame[2:62, left : left + 30].reshape(HEIGHT, 3, WIDTH, 3, 3)
    well[:] = colors[:, None, :, None, :]
    shadow = colors * 0.70
    well[:, 2, :, :, :] = shadow[:, :, None, :]
    well[:, :, :, 2, :] = shadow[:, None, :, :]


def _preview(frame, x, y, kind, enabled=True):
    color = _PALETTE[_TILES[kind]]
    if not enabled:
        color = color // 2
    for dx, dy in _SPAWN[kind]:
        col, row = x + 2 * dx, y + 2 * dy
        frame[row : row + 2, col : col + 2] = color


_FONT = {
    "0": "111101101101111",
    "1": "010110010010111",
    "2": "111001111100111",
    "3": "111001111001111",
    "4": "101101111001001",
    "5": "111100111001111",
    "6": "111100111101111",
    "7": "111001010010010",
    "8": "111101111101111",
    "9": "111101111001111",
    "A": "010101111101101",
    "D": "110101101101110",
    "E": "111100110100111",
    "H": "101101111101101",
    "I": "111010010010111",
    "L": "100100100100111",
    "N": "101111111111101",
    "O": "111101101101111",
    "P": "110101110100100",
    "R": "110101110101101",
    "S": "111100111001111",
    "W": "101101111111101",
    "Y": "101101010010010",
}
_INK = (226, 236, 246)
_STATUS = {None: "PLAY", -1: "LOSS", 0: "DRAW", 1: "WIN"}


@lru_cache(maxsize=2048)
def _raster(word):
    pixels = np.zeros((5, 4 * len(word) - 1), dtype=bool)
    for i, char in enumerate(word):
        glyph = np.frombuffer(_FONT[char].encode(), dtype=np.uint8).reshape(5, 3)
        pixels[:, i * 4 : i * 4 + 3] = glyph == ord("1")
    return pixels


def _draw_text(frame, x, y, word):
    mask = _raster(word)
    frame[y : y + 5, x : x + mask.shape[1]][mask] = _INK


_BACKDROP = np.full((64, 96, 3), (11, 16, 25), dtype=np.uint8)
for _left in (1, 63):
    _BACKDROP[1:63, _left : _left + 32] = (62, 76, 89)
for _x, _y, _word in [(36, 2, "H"), (51, 2, "N"), (35, 39, "L"), (35, 47, "P")]:
    _draw_text(_BACKDROP, _x, _y, _word)
_SOLO_BACKDROP = _BACKDROP[:, :64].copy()
_SOLO_BACKDROP[:, 63] = _BACKDROP[0, 0]

_DIGITS = {_raster(str(i)).tobytes(): str(i) for i in range(10)}


def _read_score(frame, y, x0=40, count=5):
    digits = []
    for x in range(x0, x0 + 4 * count, 4):
        glyph = frame[y : y + 5, x : x + 3, 0] == _INK[0]
        try:
            digits.append(_DIGITS[glyph.tobytes()])
        except KeyError as exc:
            raise ValueError("unrecognized score glyph in rendered HUD") from exc
    return int("".join(digits))


def read_hud(frame: np.ndarray) -> tuple[int, int | None]:
    """Read the printed line counter and PLAY/WIN/LOSS/DRAW word from RGB pixels."""
    lines = _read_score(frame, 39)
    labels = ((None, "PLAY"), (0, "END")) if frame.shape[1] == 64 else _STATUS.items()
    for outcome, word in labels:
        glyph = _raster(word)
        pixels = frame[56:61, 36 : 36 + glyph.shape[1], 0]
        if np.array_equal(pixels == _INK[0], glyph):
            return lines, outcome
    raise ValueError("unrecognized match result in rendered HUD")


def read_pieces(frame: np.ndarray) -> int:
    """Read the printed count of locked tetrominoes from RGB pixels."""
    return _read_score(frame, 47)


def read_spins(frame: np.ndarray) -> int:
    """Read T-spin line clears from the three-digit on-screen counter."""
    return _read_score(frame, 27, 36, 3)
