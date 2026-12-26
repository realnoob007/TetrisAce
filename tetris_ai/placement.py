"""Local training feedback from the visible locked cells and two NEXT pieces."""

from functools import lru_cache

import numpy as np

from .arena import _SHAPES, HEIGHT, HIDDEN, WIDTH, rotation_kicks

ROW_WEIGHTS = 0.72 ** np.maximum(np.arange(HEIGHT)[:, None] - np.arange(HEIGHT), 0)
HOLE_WEIGHTS = 0.93 ** np.arange(HEIGHT - 1, -1, -1)


@lru_cache(maxsize=7)
def drop_offsets(kind):
    # Turn in the open spawn area, move horizontally, then drop vertically.
    orientations = set()
    for shape in _SHAPES[kind]:
        left = min(x for x, y in shape)
        top = min(y for x, y in shape)
        orientations.add(tuple(sorted((x - left, y - top) for x, y in shape)))
    placements = []
    for cells in sorted(orientations):
        for left in range(WIDTH - max(x for x, y in cells)):
            placements.append([(left + x, y) for x, y in cells])
    columns, offsets = np.array(placements, dtype=np.intp).transpose(2, 0, 1)
    return columns, offsets


def landings(boards, kind, target=HEIGHT - 1):
    columns, offsets = drop_offsets(kind)
    skyline = np.where(boards.any(axis=1), boards.argmax(axis=1), HEIGHT)
    tops = (skyline[:, columns] - offsets - 1).min(axis=2)
    rows = tops[:, :, None] + offsets
    # Weight the lowest row twice as much as the one above it.
    fill = (2 * (rows == target) + (rows == target - 1)).sum(axis=2)
    return rows, columns, fill


def future_fill(board, preview, target=HEIGHT - 1):
    # A high stack can obstruct the spawn-area turns assumed by this probe.
    if board[:6].any():
        return 0.0
    rows, columns, first = landings(board[None], preview[0], target)
    children = np.repeat(board[None], len(columns), axis=0)
    children[np.arange(len(columns))[:, None], rows[0], columns] = True
    full = children.all(axis=2)
    if full.any():
        # Move cleared (now empty) rows to the top, keeping other rows in order.
        children[full] = False
        order = np.argsort(~full, axis=1, kind="stable")
        children = np.take_along_axis(children, order[:, :, None], axis=1)
    _, _, second = landings(children, preview[1], target)
    second[children[:, :6].any(axis=(1, 2))] = 0
    return float((first[0] + 0.75 * second.max(axis=1)).max())


def _shift(bits, distance):
    return bits << distance if distance >= 0 else bits >> -distance


@lru_cache(maxsize=512)
def lowest_reachable_row(visible, kind):
    board = np.frombuffer(visible, dtype=bool).reshape(HEIGHT, WIDTH)
    if not board[:6].any() and landings(board[None], kind)[0].max() == HEIGHT - 1:
        return HEIGHT - 1
    return reachable_landings(visible, kind)[0]


@lru_cache(maxsize=1024)
def reachable_landings(visible, kind):
    """Deepest row and grounded pose bitsets using the arena's ordered kicks."""
    board = np.frombuffer(visible, dtype=bool).reshape(HEIGHT, WIDTH)

    # Encode pose origins as bits. Three columns of padding prevent horizontal
    # moves and two-cell kicks from wrapping across a row boundary.
    stride = WIDTH + 6
    rows = HIDDEN + HEIGHT + 3
    free = np.zeros((rows + 3, stride + 3), dtype=bool)
    free[3 : 3 + HIDDEN, 3 : 3 + WIDTH] = True
    free[3 + HIDDEN : rows, 3 : 3 + WIDTH] = ~board
    legal = []
    shapes = _SHAPES[kind] if kind != "O" else _SHAPES[kind][:1]
    for shape in shapes:
        fits = np.logical_and.reduce([free[dy : dy + rows, dx : dx + stride] for dx, dy in shape])
        legal.append(int.from_bytes(np.packbits(fits, bitorder="little").tobytes(), "little"))
    reached = [0] * len(shapes)
    reached[0] = (1 << ((3 + HIDDEN) * stride + 6)) & legal[0]
    while True:
        expanded = reached.copy()
        for r, poses in enumerate(reached):
            expanded[r] |= ((poses << 1) | (poses >> 1) | (poses << stride)) & legal[r]
            if len(shapes) == 1:
                continue
            for direction in (1, -1, 2):
                dest = (r + direction) % 4
                pending = poses
                for dx, dy in rotation_kicks(kind, r, direction):
                    step = dy * stride + dx
                    accepted = pending & _shift(legal[dest], -step)
                    expanded[dest] |= _shift(accepted, step)
                    pending ^= accepted
                    if not pending:
                        break
        if expanded == reached:
            break
        reached = expanded
    deepest = max(
        (
            (poses.bit_length() - 1) // stride - 3 - HIDDEN + max(y for _, y in shape)
            for poses, shape in zip(reached, shapes)
            if poses
        ),
        default=0,
    )
    grounded = tuple(poses & ~(valid >> stride) for poses, valid in zip(reached, legal))
    return max(0, deepest), grounded


@lru_cache(maxsize=2048)
def tuckable_cells(visible, kind, bottom_mask):
    """Maximum covered cells in the bottom four rows filled by one reachable lock."""
    stride = WIDTH + 6
    _, grounded = reachable_landings(visible, kind)
    best = 0
    for shape, poses in zip(_SHAPES[kind], grounded):
        # hits[n] is the set of grounded origins covering at least n targets.
        hits = [poses, 0, 0, 0, 0]
        for i, (dx, dy) in enumerate(shape, 1):
            target = bottom_mask >> (dy * stride + dx)
            for n in range(i, 0, -1):
                hits[n] |= hits[n - 1] & target
        best = max(best, sum(bool(hit) for hit in hits[1:]))
        if best == 4:
            break
    return best


def target_for_piece(board, kind, cache):
    if kind not in cache:
        cache[kind] = lowest_reachable_row((board[HIDDEN:] != 0).tobytes(), kind)
    return cache[kind]


def board_components(board, preview, target=HEIGHT - 1):
    occupied = board != 0
    covered = np.maximum.accumulate(occupied, axis=0) & ~occupied
    filled = occupied.sum(axis=1)
    row_scores = 0.55 * filled + 0.085 * filled**2
    outlook = future_fill(occupied, preview)
    if target < HEIGHT - 1:
        outlook += 0.5 * future_fill(occupied, preview, target)
    quality = 0.025 * float(ROW_WEIGHTS[target] @ row_scores) + 0.008 * outlook
    cost = float(HOLE_WEIGHTS @ (0.15 * covered.sum(axis=1) + 0.08 * covered.any(axis=1)))
    heights = np.sort(np.where(occupied.any(axis=0), HEIGHT - occupied.argmax(axis=0), 0))
    middle = (heights[WIDTH // 2 - 1] + heights[WIDTH // 2]) * 0.5
    cost += 0.06 * float(np.maximum(heights - middle - 3, 0).sum())
    cost += 0.10 * max(0, int(heights[-1]) - 12)
    if covered[-4:].any():
        # Match reachable_landings' padded coordinate system.
        bottom = np.zeros((4, WIDTH + 6), dtype=bool)
        bottom[:, 3 : 3 + WIDTH] = covered[-4:]
        mask = int.from_bytes(np.packbits(bottom, bitorder="little").tobytes(), "little")
        mask <<= (HEIGHT - 4 + HIDDEN + 3) * (WIDTH + 6)
        cost -= 0.05 * tuckable_cells(occupied.tobytes(), preview[0], mask)
    return quality, cost


def board_value(board, preview):
    quality, cost = board_components(board, preview)
    return quality - cost


def placement_delta(before, after):
    quality = max(-0.18, min(0.18, after[0] - before[0]))
    return max(-2.0, min(0.18, quality + before[1] - after[1]))


def projected_score(board, pose, cache):
    kind, x, rotation, preview, y = pose
    key = kind, x, rotation, preview, y
    if key in cache:
        return cache[key]
    cells = _SHAPES[kind][rotation]
    landing = y
    while all(
        landing + dy + 1 < len(board) and not board[landing + dy + 1, x + dx] for dx, dy in cells
    ):
        landing += 1
    target = target_for_piece(board, kind, cache)
    baseline = (preview, target)
    if baseline not in cache:
        cache[baseline] = board_components(board[HIDDEN:], preview, target)
    placed = board.copy()
    for dx, dy in cells:
        placed[landing + dy, x + dx] = 1
    full = placed.all(axis=1)
    cleared = int(full.sum())
    if cleared:
        placed[cleared:] = placed[~full]
        placed[:cleared] = 0
    score = (
        placement_delta(cache[baseline], board_components(placed[HIDDEN:], preview, target))
        + cache.get("projected_line_weight", 1.0) * cleared
    )
    # Gravity alone cannot change the projected landing along this clear path.
    for height in range(y, landing + 1):
        cache[kind, x, rotation, preview, height] = score
    return score


def drop_lines(player):
    """Lines a fresh hard-drop press would clear from this pose, without altering the board."""
    cache = player.projections
    if "gaps" not in cache:
        cache["gaps"] = WIDTH - np.count_nonzero(player.board, axis=1)
        cache["near_full"] = bool(((cache["gaps"] > 0) & (cache["gaps"] <= 4)).any())
    if not cache["near_full"]:
        return 0
    key = ("drop", player.kind, player.rotation, player.x)
    poses = cache.setdefault(key, {})
    if player.y in poses:
        return poses[player.y]
    y = player.y
    while player.fits(player.x, y + 1, player.rotation):
        y += 1
    counts = {}
    for _, dy in _SHAPES[player.kind][player.rotation]:
        counts[y + dy] = counts.get(y + dy, 0) + 1
    clears = sum(int(cache["gaps"][row] == filled) for row, filled in counts.items())
    for origin in range(player.y, y + 1):
        poses[origin] = clears
    return clears
