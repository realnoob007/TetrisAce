"""Post hoc paired sensitivity analysis for the frozen 40-line study.

One observational unit is a bag seed, including both policies' runs. Timing
tests concern the direction among untied pairs, not the trimmed mean. The
bootstrap intervals describe effect sizes without multiplicity adjustment.
"""

import argparse
import hashlib
import json
from math import comb

import numpy as np

from .arena import TICK_RATE
from .sprint_results import interval, load_group
from .sprint_study import CAP
from .sprint_trials import DATA

FROZEN = DATA / "inference.json"
SEED = 407
DRAWS = 10_000
TIMES = (
    ("main", "d3", "d1"),
    ("main", "sample14", "sample7"),
    ("main", "net", "ols"),
    ("main", "parallel", "d3"),
    ("main", "batch", "parallel"),
    ("holdout", "d3", "d1"),
    ("holdout", "net", "ols"),
    ("holdout", "parallel", "d3"),
)
FAULTS = (
    ("main", "noisy-batch", "noisy-parallel"),
    ("stress", "p1-batch", "p1-parallel"),
    ("stress", "p3-batch", "p3-parallel"),
)


def exact_p(positive, negative):
    """Two-sided conditional binomial test with equal tails and null probability 0.5."""
    n = positive + negative
    tail = sum(comb(n, k) for k in range(min(positive, negative) + 1))
    return min(1.0, 2 * tail / (1 << n))


def holm(p_values):
    """Holm step-down adjusted p-values in input order."""
    m = len(p_values)
    adjusted = [0.0] * m
    bound = 0.0
    for rank, i in enumerate(sorted(range(m), key=p_values.__getitem__)):
        bound = min(1.0, max(bound, (m - rank) * p_values[i]))
        adjusted[i] = bound
    return adjusted


def iqm(values):
    """Remove floor(n / 4) observations at each tail along the final axis."""
    ordered = np.sort(values, axis=-1)
    n = ordered.shape[-1]
    if not n:
        raise ValueError("No completed pairs")
    trim = n // 4
    return ordered[..., trim : n - trim].mean(axis=-1)


def bootstrap(values):
    """Resample the signed differences to keep seed pairs intact."""
    n = len(values)
    return values[np.random.default_rng(SEED).integers(n, size=(DRAWS, n))]


def summarize_ticks(ticks):
    """Use integer ticks for exact ties, then convert estimates to seconds."""
    return {
        "n": len(ticks),
        "faster": int((ticks < 0).sum()),
        "tied": int((ticks == 0).sum()),
        "slower": int((ticks > 0).sum()),
        "iqm_s": round(float(iqm(ticks)) / TICK_RATE, 6),
        "iqm_ci95_s": interval(iqm(bootstrap(ticks)) / TICK_RATE),
    }


def matched(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("Expected nonempty paired seed sets")
    return [(a[k], b[k]) for k in sorted(a)]


def time_effect(a, b):
    def capped(row):
        return row["ticks"] if row["outcome"] == "finish" else CAP

    runs = matched(a, b)
    valid = [x["outcome"] == y["outcome"] == "finish" for x, y in runs]
    ticks = np.array([capped(x) - capped(y) for x, y in runs])
    result = summarize_ticks(ticks[valid])
    # A sensitivity estimate only. No second test is added to the family.
    result["capped"] = summarize_ticks(ticks) if not all(valid) else result.copy()
    result["p_raw"] = exact_p(result["faster"], result["slower"])
    return result


def fault_effect(a, b):
    """One binary outcome per run, retaining even early top-outs."""
    runs = matched(a, b)
    delta = np.array([int(x["errors"] > 0) - int(y["errors"] > 0) for x, y in runs])
    only_a, only_b = int((delta > 0).sum()), int((delta < 0).sum())
    both = sum(x["errors"] > 0 and y["errors"] > 0 for x, y in runs)
    return {
        "n": len(runs),
        "a_only": only_a,
        "b_only": only_b,
        "both": both,
        "neither": len(runs) - both - only_a - only_b,
        "risk_diff_pp": round(100 * float(delta.mean()), 6),
        "risk_ci95_pp": interval(100 * bootstrap(delta).mean(axis=1)),
        "p_raw": exact_p(only_a, only_b),
    }


def compute():
    files = {k: DATA / f"{k}.csv" for k in ("depth", "scoring", "motion", "holdout", "stress")}
    data = {k: load_group(path, k) for k, path in files.items()}
    data["main"] = {**data["depth"], **data["scoring"], **data["motion"]}
    result = {
        "method": {
            "scope": "Post hoc exploratory contrasts, A minus B, paired by bag seed.",
            "time": "Exact two-sided sign test of faster versus slower among untied complete pairs.",
            "iqm": "Mean of paired time differences after trimming floor(n/4) from each tail.",
            "capped_s": CAP / TICK_RATE,
            "fault": "Exact two-sided McNemar test for at least one failed occupancy check per run.",
            "adjustment": "Holm over the eight time and three fault tests only.",
            "bootstrap": "Pointwise percentile intervals at 2.5% and 97.5%. Resample sorted seed pairs.",
            "seed": SEED,
            "draws": DRAWS,
        },
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values()},
    }
    family = []
    for contrasts, analyze in ((TIMES, time_effect), (FAULTS, fault_effect)):
        for group, a, b in contrasts:
            effect = analyze(data[group][a], data[group][b])
            result.setdefault(group, {})[f"{a}-{b}"] = effect
            family.append(effect)
    for row, p in zip(family, holm([r["p_raw"] for r in family]), strict=True):
        row["p_holm"] = p
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze", action="store_true", help="replace the published sensitivity estimates"
    )
    args = parser.parse_args()
    results = compute()
    if args.freeze:
        FROZEN.write_bytes((json.dumps(results, indent=2, allow_nan=False) + "\n").encode())
    if json.loads(FROZEN.read_bytes()) != results:
        raise SystemExit("The paired sensitivity estimates or source CSVs have changed")
    print(
        "Verified 8 sign tests, 3 exact McNemar tests, Holm adjustment and paired sensitivity intervals."
    )


if __name__ == "__main__":
    main()
