"""Paired 40-line preview ablation on local RGB observations. No desktop input."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from .arena import HARD, TICK_RATE, Arena
from .landing_policy import LandingPolicy

PROFILE = Path(__file__).resolve().parents[1] / "profiles/classic/landing.json"
CAP = 90 * TICK_RATE


@dataclass(frozen=True)
class Trial:
    seed: int
    previews: int
    ticks: int
    lines: int
    pieces: int
    presses: int
    hard_drops: int
    outcome: str


def play(seed, previews, *, limit=CAP):
    config = json.loads(PROFILE.read_bytes())
    policy = LandingPolicy(config["weights"], config["update"], previews=previews)
    arena = Arena(seed, solo=True, max_ticks=limit)
    memory = None
    previous = presses = drops = 0
    for tick in range(1, limit + 1):
        action, memory = policy.act(arena.observe(0), memory)
        pressed = action & ~previous
        presses += pressed.bit_count()
        drops += bool(pressed & HARD)
        previous = action
        arena.step(action)
        # The evaluator alone reads these counters, after dispatch.
        p = arena._players[0]
        if p.lines >= 40 or p.dead:
            break
    outcome = "finish" if p.lines >= 40 else "topout" if p.dead else "timeout"
    return Trial(seed, previews, tick, p.lines, p.pieces, presses, drops, outcome)


def paired(seed):
    return [play(seed, count) for count in range(3)]


def summarize(trials):
    groups = {n: {} for n in range(3)}
    for row in trials:
        if row.seed in groups[row.previews]:
            raise ValueError("duplicate seed and preview setting")
        groups[row.previews][row.seed] = row
    if not groups[0] or any(group.keys() != groups[0].keys() for group in groups.values()):
        raise ValueError("unpaired experiment")
    result = []
    for count, group in groups.items():
        completed = [r for r in group.values() if r.outcome == "finish"]
        common = [r for r in completed if groups[0][r.seed].outcome == "finish"]
        paired_ticks = [r.ticks - groups[0][r.seed].ticks for r in common]
        result.append(
            dict(
                previews=count,
                trials=len(group),
                completed=len(completed),
                topouts=sum(r.outcome == "topout" for r in group.values()),
                median_seconds=median(r.ticks for r in completed) / TICK_RATE if completed else None,
                median_pieces=median(r.pieces for r in completed) if completed else None,
                median_presses=median(r.presses for r in completed) if completed else None,
                paired_finishes=len(common),
                median_delta_seconds=median(paired_ticks) / TICK_RATE if common else None,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("runs/study/sprint.csv"))
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1:
        parser.error("count and workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        trials = [r for batch in pool.map(paired, range(args.count)) for r in batch]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(trials[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(asdict, trials))
    print(json.dumps(summarize(trials), indent=2))


if __name__ == "__main__":
    main()
