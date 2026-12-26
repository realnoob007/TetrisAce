"""Teach opening key sequences using only the two visible NEXT pieces for lookahead."""

from functools import lru_cache

import numpy as np

from .arena import _SHAPES, CCW, CW, FLIP, HARD, HEIGHT, HIDDEN, LEFT, RIGHT, WIDTH, Arena


@lru_cache(maxsize=7)
def _poses(kind):
    poses, columns, offsets = [], [], []
    seen = set()
    for rotation, cells in enumerate(_SHAPES[kind]):
        dx, dy = np.array(cells).T
        silhouette = tuple(sorted(zip(dx - dx.min(), dy - dy.min())))
        if silhouette in seen:
            continue
        seen.add(silhouette)
        for x in range(-int(dx.min()), WIDTH - int(dx.max())):
            poses.append((x, rotation))
            columns.append(x + dx)
            offsets.append(dy)
    return poses, np.array(columns), np.array(offsets)


def landing_features(boards, kind):
    _, cols, dy = _poses(kind)
    n = len(cols)
    heights = np.where(boards.any(1), boards.argmax(1), HEIGHT)
    y = (heights[:, cols] - dy - 1).min(2)
    children = np.repeat(boards, n, axis=0)
    rows = (y[:, :, None] + dy).reshape(-1, 4)
    children[np.arange(len(children))[:, None], rows.clip(0), np.tile(cols, (len(boards), 1))] = True
    full = children.all(2)
    lines = full.sum(1)
    if full.any():
        children[full] = False
        children = np.take_along_axis(
            children, np.argsort(~full, axis=1, kind="stable")[:, :, None], axis=1
        )
    roof = np.where(children.any(1), HEIGHT - children.argmax(1), 0)
    holes = roof.sum(1) - children.sum((1, 2))
    features = np.column_stack(
        (
            lines,
            -holes,
            -roof.sum(1),
            -np.abs(np.diff(roof)).sum(1),
            -roof.max(1),
            children[:, -1].sum(1),
        )
    )
    return children, features, y.flatten() >= 0


def _placements(boards, kind):
    children, features, legal = landing_features(boards, kind)
    score = features @ (2.5, 4.0, 0.35, 0.6, 0.8, 0.18)
    score[~legal] = -1e4
    return children, score


def opening_target(player):
    """Three-piece beam search over straight drops for low, accessible opening stacks."""
    poses, _, _ = _poses(player.kind)
    boards, score = _placements((player.board[None, HIDDEN:] != 0), player.kind)
    # Prefer a shorter key sequence when two placements have equal board value.
    score -= np.array([0.025 * abs(x - player.x) + 0.02 * (r != player.rotation) for x, r in poses])
    origin = np.arange(len(poses))
    for depth, kind in enumerate((player.queue[0], player.queue[1]), 1):
        best = np.argsort(-score, kind="stable")[:5]
        boards, future = _placements(boards[best], kind)
        n = len(_poses(kind)[0])
        score = np.repeat(score[best], n) + 0.72**depth * future
        origin = np.repeat(origin[best], n)
    return poses[origin[score.argmax()]]


def target_key(player, target):
    x, rotation = target
    turn = (rotation - player.rotation) % 4
    if turn:
        key = (0, CW, FLIP, CCW)[turn]
    elif x != player.x:
        key = LEFT if x < player.x else RIGHT
    else:
        key = HARD
    return 0 if player.previous_keys & key else key


@lru_cache(maxsize=48)
def _episode(seed, masks):
    board = Arena(seed, 128, solo=True)
    player = board._players[0]
    frames, actions, previous = [], [], []
    old_piece = -1
    for _ in range(128):
        if player.pieces != old_piece:
            target = opening_target(player)
            old_piece = player.pieces
        key = target_key(player, target)
        frames.append(board.observe(0))
        previous.append(masks.index(player.previous_keys))
        actions.append(masks.index(key))
        board.step(key)
        if player.dead:
            break
    return np.stack(frames), np.array(previous), np.array(actions)


def train_openings(policy, optimizer, update, seed):
    import torch
    from torch.nn import functional as F

    device = policy.actor.weight.device
    rng = np.random.default_rng([seed, update])
    # Add one board stream per update. All sample selection derives from the
    # update number so a restart uses the same training distribution.
    end = update + 48
    masks = tuple(policy.action_masks)
    losses = []
    for _ in range(8):
        windows = []
        for stream in rng.integers(end - 48, end, size=24):
            episode = _episode(2**34 + seed + int(stream), masks)
            start = rng.integers(len(episode[0]) - 8 + 1)
            windows.append([field[start : start + 8] for field in episode])
        frames, previous, actions = [
            torch.as_tensor(np.stack(fields), device=device) for fields in zip(*windows)
        ]
        features = policy.encode(frames.flatten(0, 1)).reshape(len(frames), 8, -1)
        hidden = None
        logits = []
        for t in range(8):
            scores, _, hidden = policy.from_features(features[:, t], hidden, previous[:, t])
            logits.append(scores)
        # Let the first two frames establish context for slices starting mid-piece.
        loss = F.cross_entropy(torch.stack(logits[2:], 1).flatten(0, 1), actions[:, 2:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()
