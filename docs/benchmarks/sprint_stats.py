"""Recompute the paired preview effect using only Python and NumPy."""

import csv
from pathlib import Path

import numpy as np


def analyze(path):
    with Path(path).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    trials = {(int(r["previews"]), int(r["seed"])): r for r in rows}
    expected = {(n, seed) for n in range(3) for seed in range(100)}
    if trials.keys() != expected or len(rows) != len(expected):
        raise ValueError("expected three observations per seed for seeds 0 through 99")
    for r in rows:
        if r["outcome"] != "finish" or not 40 <= int(r["lines"]) <= 43:
            raise ValueError("report incomplete trials separately before comparing finish times")
        if not 0 < int(r["hard_drops"]) <= int(r["pieces"]) <= int(r["ticks"]) <= 2700:
            raise ValueError("invalid sprint counts")
    ticks = np.array([[int(trials[n, s]["ticks"]) for s in range(100)] for n in range(3)])
    idx = np.random.default_rng(40).integers(0, 100, size=(10000, 100))
    for n in range(3):
        group = [trials[n, seed] for seed in range(100)]
        median = {k: float(np.median([int(r[k]) for r in group])) for k in ("pieces", "presses")}
        print(n, "previews", np.median(ticks[n]) / 30, "seconds", median)
    effects = {}
    for n, control in ((1, 0), (2, 0), (2, 1)):
        delta = ticks[n] - ticks[control]
        interval = np.percentile(np.median(delta[idx], axis=1), [2.5, 97.5]) / 30
        effects[n, control] = dict(
            seconds=float(np.median(delta) / 30),
            interval=interval.tolist(),
            faster=int(sum(delta < 0)),
            tied=int(sum(delta == 0)),
            slower=int(sum(delta > 0)),
        )
    return effects


if __name__ == "__main__":
    for pair, result in analyze(Path(__file__).with_name("sprint.csv")).items():
        print(pair, result)
