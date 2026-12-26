"""Audit feature collisions, controller invariants and paired transfer rates."""

import argparse
import json

import numpy as np

from . import sprint_transfer
from .arena import _SHAPES, HEIGHT, TICK_RATE, WIDTH, Arena
from .opening_course import _poses, landing_features
from .sprint_net import EXPORT, VALID, _teacher, _trajectory, load_network
from .sprint_results import load_group
from .sprint_trials import DATA, WEIGHTS

PUBLISHED = DATA / "diagnostics.json"
TOL = 1e-8


def collisions(features, scores):
    """Count groups with unequal raw teacher scores at a single decision."""
    grouped = {}
    for x, y in zip(features, scores, strict=True):
        grouped.setdefault(tuple(x), []).append(float(y))
    conflicts = [g for g in grouped.values() if max(g) - min(g) > TOL]
    return {
        "positions": 1,
        "candidates": len(scores),
        "feature_groups": len(grouped),
        "conflict_groups": len(conflicts),
        "conflict_candidates": sum(map(len, conflicts)),
        "conflict_positions": int(bool(conflicts)),
        "best_conflict_positions": int(any(max(scores) - max(g) <= TOL for g in conflicts)),
    }


def validation():
    total = {}
    for seed in VALID:
        for features, scores in _trajectory(seed):
            for key, value in collisions(features, scores).items():
                total[key] = total.get(key, 0) + value
    return {"seeds": len(VALID), "raw_tolerance": TOL, **total}


def example():
    """Show the first validation decision, with all legal candidate indices intact."""
    seed = VALID.start
    player = Arena(seed, solo=True)._players[0]
    kind = player.kind
    pieces = (kind, player.queue[0], player.queue[1])
    empty = np.zeros((HEIGHT, WIDTH), dtype=bool)
    roots, x, y = _teacher(empty, pieces, WEIGHTS)
    # _teacher filters invalid paths. Confirm alignment before reporting pose indices.
    np.testing.assert_array_equal(roots, landing_features(empty[None], kind)[0])
    i = int(y.argmax())
    alternatives = np.flatnonzero((x == x[i]).all(1) & (y[i] - y > TOL))
    if not len(alternatives):
        raise ValueError("The example no longer contains an unequal-score pair")
    net = load_network()
    raw = json.loads(EXPORT.read_bytes())
    calibrated = y * raw["target_scale"] + raw["target_offset"]
    neural, ols = net.score(x), net.ols(x)

    def candidate(index):
        origin, rotation = _poses(kind)[0][index]
        return dict(
            left_column=1 + origin + min(dx for dx, _ in _SHAPES[kind][rotation]),
            rotation=rotation,
            board=["".join("#" if occupied else "." for occupied in row) for row in roots[index]],
            teacher_raw=round(float(y[index]), 8),
            teacher_calibrated=round(float(calibrated[index]), 8),
            network=round(float(neural[index]), 8),
            ols=round(float(ols[index]), 8),
        )

    return dict(
        seed=seed,
        decision=1,
        pieces=list(pieces),
        features=x[i].tolist(),
        optimal_count=int((y.max() - y <= TOL).sum()),
        best=candidate(i),
        alternative=candidate(int(alternatives[0])),
    )


def compare(reference, variant, *, timing):
    """Compare each seed before aggregating. Differences can cancel across runs."""
    if not reference or reference.keys() != variant.keys():
        raise ValueError("Require complete nonempty paired seeds")
    counts = ("presses", "shifts", "turns", "drops", "pieces")
    rows = [(a, variant[seed]) for seed, a in reference.items()]
    result = dict(
        pairs=len(rows),
        both_finished=sum(a["outcome"] == b["outcome"] == "finish" for a, b in rows),
        same_path=sum(a["trajectory"] == b["trajectory"] for a, b in rows),
        same_counts=sum(all(a[k] == b[k] for k in counts) for a, b in rows),
        combined_ticks=sum(b["combined"] for _, b in rows),
        saved_ticks=sum(a["ticks"] - b["ticks"] for a, b in rows),
    )
    if timing:
        result["exact_tick_identity"] = sum(a["ticks"] - b["ticks"] == b["combined"] for a, b in rows)
    return result


def controls():
    def read(group):
        return load_group(DATA / f"{group}.csv", group)

    holdout = read("holdout")
    stress = read("stress")
    return {
        "main": compare(read("depth")["d3"], read("motion")["parallel"], timing=True),
        "holdout": compare(holdout["d3"], holdout["parallel"], timing=True),
        **{
            k: compare(stress["parallel"], stress[k], timing=False)
            for k in ("p1-parallel", "p3-parallel")
        },
    }


def _rate_differences(delta, ticks):
    """Compare pooled and equal-seed rates over the final (seed) axis."""
    scale = 60 * TICK_RATE
    pooled = scale * delta.sum(axis=-1) / ticks.sum(axis=-1)
    equal = (scale * delta / ticks).mean(axis=-1)
    return {
        "duration_weighted": pooled,
        "equal_seed": equal,
        "equal_minus_weighted": equal - pooled,
    }


def transfer_rates(rows):
    """Bootstrap D3 minus D1, keeping both seats and both players in each seed."""
    games = sprint_transfer.validate(rows)
    n = len(sprint_transfer.SEEDS)
    seed, draws = 640, 10_000
    indices = np.random.default_rng(seed).integers(0, n, (draws, n))

    # validate returns both seat assignments adjacent in ascending seed order.
    def totals(key):
        return np.array([r[key] for r in games], dtype=np.int64).reshape(n, 2).sum(axis=1)

    ticks = totals("ticks")
    estimates = {}
    for metric in ("lines", "produced", "sent"):
        delta = totals(f"d3_{metric}") - totals(f"d1_{metric}")
        point = _rate_differences(delta, ticks)
        samples = _rate_differences(delta[indices], ticks[indices])
        estimates[metric] = {
            key: {
                "estimate": round(float(value), 4),
                "ci95": np.percentile(samples[key], [2.5, 97.5]).round(4).tolist(),
            }
            for key, value in point.items()
        }
    return dict(
        seeds=n,
        games=len(games),
        bootstrap_seed=seed,
        bootstrap_draws=draws,
        d3_minus_d1_per_minute=estimates,
    )


def compute():
    return {
        "validation": validation(),
        "example": example(),
        "controls": controls(),
        "transfer": transfer_rates(sprint_transfer.read_rows()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="replace the reviewed diagnostic table")
    args = parser.parse_args()
    result = compute()
    if args.freeze:
        PUBLISHED.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    if json.loads(PUBLISHED.read_bytes()) != result:
        raise SystemExit("Recomputed diagnostics differ from diagnostics.json")
    print("Verified feature collisions, the validation example, controller checks and transfer rates.")


if __name__ == "__main__":
    main()
