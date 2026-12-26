"""Transfer two frozen RGB sprint policies to simultaneous, local Arena play."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .arena import TICK_RATE, Arena
from .landing_policy import LandingPolicy
from .sprint_study import PROFILE

SEEDS = range(640000, 640064)
LIMIT = 120 * TICK_RATE
SNAPSHOT = 10 * TICK_RATE
PUBLISHED = Path(__file__).resolve().parents[1] / "docs/benchmarks/40l/transfer.csv"
POLICIES = ("d3", "d1")
COUNTERS = ("dead", "lines", "pieces", "produced", "cancelled", "clashed", "sent", "risen", "pending")
EARLY = ("height10", "holes10", "risen10")
FIELDS = ("seed", "d3_seat", "ticks", *(f"{p}_{k}" for p in POLICIES for k in COUNTERS + EARLY))


class _Meter:
    """Pass through the actual score and transfer hooks without duplicating the attack rules."""

    def __init__(self, player):
        self.produced = self.cancelled = self.received = 0
        self.early = dict.fromkeys(EARLY, -1)
        self.player = player
        self.attack, self.receive = player.attack, player.receive
        player.attack, player.receive = self._score, self._receive

    def _score(self, cleared, spin):
        produced = self.attack(cleared, spin)
        self.produced += produced
        # Both locks are scored before Arena cancels either incoming queue.
        self.cancelled += min(produced, len(self.player.garbage))
        return produced

    def _receive(self, count):
        self.received += count
        return self.receive(count)

    def snapshot(self):
        occupied = self.player.board != 0
        heights = np.where(occupied.any(0), len(occupied) - occupied.argmax(0), 0)
        self.early = {
            "height10": int(heights.max()),
            "holes10": int(heights.sum() - occupied.sum()),
            "risen10": self.received - self.cancelled - len(self.player.garbage),
        }

    def counters(self, sent):
        p = self.player
        pending = len(p.garbage)
        return {
            "dead": int(p.dead),
            "lines": p.lines,
            "pieces": p.pieces,
            "produced": self.produced,
            "cancelled": self.cancelled,
            "clashed": self.produced - self.cancelled - sent,
            "sent": sent,
            "risen": self.received - self.cancelled - pending,
            "pending": pending,
            **self.early,
        }


def play(seed, d3_seat, *, limit=LIMIT):
    """Play until the first death or the limit, retaining double deaths and timeouts."""
    if d3_seat not in (0, 1):
        raise ValueError("d3_seat must be zero or one")
    config = json.loads(PROFILE.read_bytes())
    arena = Arena(seed, max_ticks=limit, solo=False)
    meters = [_Meter(p) for p in arena._players]
    policies = [
        LandingPolicy(config["weights"], config["update"], previews=2 if seat == d3_seat else 0)
        for seat in (0, 1)
    ]
    memory = [None, None]
    for tick in range(1, limit + 1):
        keys = []
        for seat, policy in enumerate(policies):
            # Own well and HUD have the same coordinates as solo play. Remove the other well.
            frame = arena.observe(seat)[:, :64].copy()
            action, memory[seat] = policy.act(frame, memory[seat])
            keys.append(action)
        arena.step(*keys)
        if tick == SNAPSHOT:
            for meter in meters:
                meter.snapshot()
        if arena._outcomes[0] is not None:
            break
    row = dict(seed=seed, d3_seat=d3_seat, ticks=tick)
    for label, seat in zip(POLICIES, (d3_seat, 1 - d3_seat), strict=True):
        values = meters[seat].counters(meters[1 - seat].received)
        row.update({f"{label}_{k}": v for k, v in values.items()})
    return row


def paired(seed):
    return play(seed, 0), play(seed, 1)


def validate(rows):
    """Enforce complete pairs, symmetric seats and conservation of all attack rows."""
    games = {}
    for row in rows:
        key = row["seed"], row["d3_seat"]
        if key in games:
            raise ValueError(f"duplicate game {key}")
        if not 0 < row["ticks"] <= LIMIT:
            raise ValueError(f"invalid count or clock {key}")
        for label, other in (POLICIES, POLICIES[::-1]):
            if any(row[f"{label}_{k}"] < 0 for k in COUNTERS):
                raise ValueError(f"negative counter {key}")
            early = [row[f"{label}_{k}"] for k in EARLY]
            if row["ticks"] < SNAPSHOT:
                if any(value != -1 for value in early):
                    raise ValueError(f"unexpected snapshot {key}")
            elif min(early) < 0 or early[2] > row[f"{label}_risen"]:
                raise ValueError(f"invalid snapshot {key}")
            if row[f"{label}_dead"] not in (0, 1):
                raise ValueError(f"invalid top-out flag {key}")
            gross = sum(row[f"{label}_{k}"] for k in ("cancelled", "clashed", "sent"))
            incoming = sum(row[f"{label}_{k}"] for k in ("cancelled", "risen", "pending"))
            if gross != row[f"{label}_produced"] or incoming != row[f"{other}_sent"]:
                raise ValueError(f"invalid attack accounting {key}")
        if row["d1_clashed"] != row["d3_clashed"]:
            raise ValueError(f"unequal clash counts {key}")
        if not (row["d1_dead"] or row["d3_dead"]) and row["ticks"] != LIMIT:
            raise ValueError(f"premature draw {key}")
        games[key] = row
    if games.keys() != {(seed, side) for seed in SEEDS for side in (0, 1)}:
        raise ValueError("expected both seats for all 64 seeds")
    for seed in SEEDS:
        if games[seed, 0] != dict(games[seed, 1], d3_seat=0):
            raise ValueError(f"seat asymmetry on seed {seed}")
    return [games[key] for key in sorted(games)]


def summarize(rows):
    games = validate(rows)
    n = len(SEEDS)
    idx = np.random.default_rng(640).integers(0, n, (10_000, n))

    def counts(key):
        return np.array([r[key] for r in games], dtype=np.int64)

    def resample(values):
        return values.reshape(n, 2).sum(axis=1)[idx].sum(axis=1)

    def interval(values):
        return np.percentile(values, [2.5, 97.5]).round(4).tolist()

    ticks = counts("ticks")
    total = len(games)
    scale = 60 * TICK_RATE
    dead = counts("d1_dead") + counts("d3_dead")
    outcome = counts("d1_dead") - counts("d3_dead")
    points = (outcome + 1) / 2
    result = dict(
        seeds=n,
        games=total,
        median_seconds=round(float(np.median(ticks)) / TICK_RATE, 4),
        timeouts=int((dead == 0).sum()),
        double_deaths=int((dead == 2).sum()),
        d3_win_pct=round(100 * int((outcome == 1).sum()) / total, 4),
        d3_win_pct_ci95=interval(100 * resample(outcome == 1) / total),
        d3_point_pct=round(100 * float(points.mean()), 4),
        d3_point_pct_ci95=interval(100 * resample(points) / total),
    )
    for p, win in zip(POLICIES, (1, -1), strict=True):
        totals = {k: int(counts(f"{p}_{k}").sum()) for k in COUNTERS}
        result[p] = dict(
            totals,
            wins=int((outcome == win).sum()),
            **{
                f"{metric}_per_minute": round(scale * totals[metric] / int(ticks.sum()), 4)
                for metric in ("lines", "produced", "sent")
            },
        )
    for metric in ("lines", "produced", "sent"):
        diff = counts(f"d3_{metric}") - counts(f"d1_{metric}")
        result[f"{metric}_delta_per_minute"] = round(scale * int(diff.sum()) / int(ticks.sum()), 4)
        result[f"{metric}_delta_per_minute_ci95"] = interval(scale * resample(diff) / resample(ticks))
    # Exploratory fixed-time snapshots must keep both players and both seats together.
    result["snapshot_games"] = int((ticks >= SNAPSHOT).sum())
    if result["snapshot_games"] == total:
        for metric in EARLY:
            for p in POLICIES:
                result[p][metric] = round(float(counts(f"{p}_{metric}").mean()), 4)
            diff = counts(f"d3_{metric}") - counts(f"d1_{metric}")
            result[f"{metric}_delta"] = round(float(diff.mean()), 4)
            result[f"{metric}_delta_ci95"] = interval(resample(diff) / total)
    return result


def read_rows(path=PUBLISHED):
    with path.open(encoding="ascii", newline="") as file:
        reader = csv.reader(file)
        if tuple(next(reader, ())) != FIELDS:
            raise ValueError("invalid transfer CSV columns")
        return [dict(zip(FIELDS, map(int, row), strict=True)) for row in reader]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check and summarize the published CSV")
    parser.add_argument("--output", type=Path, default=Path("runs/study/transfer.csv"))
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(summarize(read_rows()), indent=2))
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [game for pair in pool.map(paired, SEEDS) for game in pair]
    result = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
