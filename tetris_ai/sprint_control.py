"""Two key schedulers for the local, synchronous 30 Hz sprint experiment.

Both follow the same canonical straight-drop poses as LandingPolicy. Arena
processes one horizontal tap, then rotation, then a hard drop within each tick.
Parallel waits for an observed alignment before dropping. Batch can drop on
the final input tick in clear air. Its prediction is specific to Arena's
deterministic input contract and does not assume desktop key delivery.
"""

from .arena import _SHAPES, CCW, CW, FLIP, HARD, HEIGHT, LEFT, RIGHT, WIDTH
from .landing_policy import Feedback

_EXTENTS = {
    kind: tuple((min(x for x, _ in pose), max(x for x, _ in pose)) for pose in poses)
    for kind, poses in _SHAPES.items()
}


def _align(hidden: Feedback, kind: str, left: int, rotation: int) -> tuple[int, bool]:
    """Predict one tap and turn without relying on a wall kick or auto-repeat."""
    xmin, xmax = _EXTENTS[kind][rotation]
    target_min, target_max = _EXTENTS[kind][hidden.rotation]
    # Rotation preserves the pivot's origin, not the visible left edge.
    origin = left - xmin
    distance = hidden.left - target_min - origin
    step = int(distance > 0) - int(distance < 0)
    move = LEFT if step < 0 else RIGHT if step > 0 else 0
    if move & hidden.previous_key or not (0 <= left + step and origin + step + xmax < WIDTH):
        step = move = 0
    origin += step
    turn = (0, CW, FLIP, CCW)[(hidden.rotation - rotation) % 4]
    if turn & hidden.previous_key or not (0 <= origin + target_min and origin + target_max < WIDTH):
        turn = 0
    aligned = (rotation == hidden.rotation or bool(turn)) and distance == step
    return move | turn, aligned


def control(mode: str, hidden: Feedback, kind: str, left: int, rotation: int) -> int:
    """Update RGB feedback in place and return the keys held this tick."""
    if mode not in ("parallel", "batch"):
        raise ValueError("expected parallel or batch")
    key = 0
    if not hidden.drop_sent:
        if hidden.waiting and hidden.last_pose == (left, rotation):
            hidden.waiting -= 1
        else:
            key, aligned = _align(hidden, kind, left, rotation)
            if aligned and not hidden.previous_key & HARD:
                if not key:
                    key = HARD
                elif mode == "batch":
                    # signature[0] is the decoded 20x10 boolean stack. Delay
                    # commitment around a high stack or a missing observation.
                    stack = hidden.signature[0] if hidden.signature else None
                    if (
                        isinstance(stack, bytes)
                        and len(stack) == HEIGHT * WIDTH
                        and not any(stack[: 4 * WIDTH])
                    ):
                        key |= HARD
    if key:
        hidden.last_pose = (left, rotation)
        hidden.drop_sent = bool(key & HARD)
        hidden.waiting = 4
    hidden.previous_key = key
    return key
