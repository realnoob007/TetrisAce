"""Greedy, unaided solo evaluation with per-game opportunity and tail statistics."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .arena import HARD, HOLD, Arena
from .learning import Policy, load_policy
from .live_io import write_json
from .placement import drop_lines


@torch.inference_mode()
def evaluate(policy, first_seed, size, ticks):
    boards = [Arena(first_seed + i, ticks, solo=True) for i in range(size)]
    memories = [None] * size
    hidden = previous = None
    seen = [False] * size
    traces = [
        dict(
            seed=first_seed + i,
            clears=[],
            opportunities=0,
            missed=0,
            converted=0,
            repeated_hard_without_edge=0,
            pieces=0,
            topout=False,
        )
        for i in range(size)
    ]
    for t in range(ticks):
        live = [i for i, b in enumerate(boards) if not b._players[0].dead]
        if not live:
            break
        if isinstance(policy, Policy):
            frames = np.stack([b.observe(0) for b in boards])
            scores, _, hidden = policy(
                torch.as_tensor(frames, device=policy.actor.weight.device), hidden, previous
            )
            previous = scores.argmax(1)
            keys = [policy.action_masks[j] for j in previous.tolist()]
        for i in live:
            b, log = boards[i], traces[i]
            if isinstance(policy, Policy):
                key = keys[i]
            else:
                key, memories[i] = policy.act(b.observe(0), memories[i])
            p = b._players[0]
            before, old_lines = p.pieces, p.lines
            pressed = key & ~p.previous_keys
            if not seen[i] and not p.previous_keys & HARD and drop_lines(p):
                seen[i] = True
                log["opportunities"] += 1
            if pressed & HOLD and p.can_hold:
                log["missed"] += int(seen[i])
                seen[i] = False
            log["repeated_hard_without_edge"] += int(bool(key & p.previous_keys & HARD))
            b.step(key)
            if before != p.pieces:
                lines = p.lines - old_lines
                if lines:
                    log["clears"].append([t + 1, lines])
                if seen[i]:
                    log["converted"] += int(lines > 0 and bool(pressed & HARD))
                    log["missed"] += int(lines == 0)
                seen[i] = False
            log.update(pieces=p.pieces, topout=bool(p.dead))
    counts = [len(g["clears"]) for g in traces]
    return dict(
        first_seed=first_seed,
        games=size,
        ticks=ticks,
        zero=sum(n == 0 for n in counts),
        ten_or_more=sum(n >= 10 for n in counts),
        worst=min(counts),
        p10=float(np.percentile(counts, 10)),
        median=float(np.median(counts)),
        second_half_ten=sum(sum(t > ticks // 2 for t, _ in g["clears"]) >= 10 for g in traces),
        topouts=sum(g["topout"] for g in traces),
        traces=traces,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--size", type=int, default=24)
    p.add_argument("--ticks", type=int, default=1200)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    policy = load_policy(a.checkpoint, "cpu")
    results = []
    for start in a.seeds:
        result = evaluate(policy, start, a.size, a.ticks)
        results.append(result)
        print({k: v for k, v in result.items() if k != "traces"}, flush=True)
        write_json(
            a.output,
            dict(checkpoint=str(a.checkpoint), update=policy.checkpoint_update, groups=results),
        )


if __name__ == "__main__":
    main()
