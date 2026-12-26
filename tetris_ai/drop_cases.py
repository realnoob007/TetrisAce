"""Paired simulator probes for learning when a hard drop earns a clear."""

import copy
import random
from functools import lru_cache

import numpy as np

from .arena import HARD, Arena
from .placement import drop_lines


def clearing_actions(player, masks):
    result = []
    for mask in masks:
        clears = 0
        if mask & HARD and not player.previous_keys & HARD:
            probe = copy.copy(player)
            probe.board = player.board.copy()
            probe.projections = {}
            lock = probe.tick(mask)
            clears = lock[0] if lock else 0
        result.append(clears > 0)
    return result


def paired_examples(seed, desired, action_masks):
    rng = random.Random(seed)
    frames, targets = [], []
    while len(frames) < 2 * desired:
        # Training probe seeds are disjoint from the fixed evaluation ranges.
        board = Arena(rng.randrange(2**32, 2**33), 8, "practice", solo=True)
        player = board._players[0]
        player.y += rng.randrange(13)
        poses = [(x, r) for r in range(4) for x in range(-2, 10)]
        rng.shuffle(poses)
        for x, r in poses:
            player.x, player.rotation = x, r
            if not player.fits(x, player.y, r) or not drop_lines(player):
                continue
            neighbors = [x - 1, x + 1]
            rng.shuffle(neighbors)
            for other in neighbors:
                player.x = other
                if not player.fits(other, player.y, r) or drop_lines(player):
                    continue
                for column in (x, other):
                    player.x = column
                    frames.append(board.observe(0))
                    targets.append(clearing_actions(player, action_masks))
                break
            else:
                continue
            break
    return np.stack(frames), np.asarray(targets)


@lru_cache(maxsize=16)
def probe_batch(seed, action_masks):
    # Revisit small batches between refreshes without retaining an unbounded pixel buffer.
    return paired_examples(seed, 32, action_masks)


def train_drop_probes(policy, optimizer, seed, replay=None):
    import torch
    from torch.nn import functional as F

    device = policy.actor.weight.device
    masks = tuple(policy.action_masks)
    plain = masks.index(HARD)
    hard = torch.tensor([bool(mask & HARD) for mask in masks], device=device)
    if replay is None:
        frames, clears = probe_batch(seed, masks)
        logits, _, _ = policy(torch.as_tensor(frames, device=device))
    else:
        from .drop_replay import replay_logits

        indices = np.random.default_rng(seed).integers(len(replay["pairs"]), size=32)
        logits = replay_logits(policy, replay, indices)
        clears = replay["clears"][indices].reshape(-1, len(masks))
    clears = torch.as_tensor(clears, device=device)
    logp = logits.log_softmax(dim=-1)
    # Aligned examples reward committing. On matched near misses explicitly preserve
    # moving/rotating and dropping in one tick when that action really clears.
    safe = ~hard | clears[1::2]
    near_loss = -torch.logsumexp(logp[1::2].masked_fill(~safe, -torch.inf), dim=-1).mean()
    aligned_loss = -logp[::2, plain].mean()
    others = [i for i in range(len(masks)) if i != plain]
    odds = logits[:, plain] - torch.logsumexp(logits[:, others], dim=-1)
    rank_loss = F.softplus(1.0 - (odds[::2] - odds[1::2])).mean()
    loss = 0.15 * (aligned_loss + near_loss + rank_loss)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()
