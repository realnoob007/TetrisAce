"""Post hoc training-seed sensitivity on a fixed set of 100 previously tested 40L streams."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .arena import TICK_RATE
from .sprint_net import (
    EXPORT,
    INITIALIZATION,
    VALID,
    Network,
    _dataset,
    _fit,
    _metrics,
    _trajectory,
    load_network,
)
from .sprint_results import STRINGS, load_group, paired
from .sprint_study import CAP
from .sprint_trials import DATA, GROUPS, play

FITS = range(INITIALIZATION, INITIALIZATION + 5)
START, COUNT, _ = GROUPS["holdout"]
STREAMS = range(START, START + COUNT)
REFERENCE = DATA / "holdout.csv"


def _parameters(model):
    """Normalization and OLS are common to all fits and recorded in network.json."""
    return [{"weight": w.tolist(), "bias": b.tolist()} for w, b in model.layers]


def _fingerprint(model):
    h = hashlib.sha256()
    for x in (model.mean, model.scale, *(array for layer in model.layers for array in layer)):
        h.update(np.asarray(x, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def _restore(layers, original):
    arrays = []
    for row, (w, b) in zip(layers, original.layers, strict=True):
        pair = np.asarray(row["weight"], float), np.asarray(row["bias"], float)
        for x, ref in zip(pair, (w, b), strict=True):
            if x.shape != ref.shape or not np.isfinite(x).all():
                raise ValueError("Invalid layer")
        arrays.append(pair)
    return Network(original.mean, original.scale, tuple(arrays), original.control)


def _fit_all(workers):
    _, x, y, validation, a, b, _ = _dataset(workers)
    frozen = load_network()
    for seed in FITS:
        model = _fit(x, y, seed=seed)
        for name in ("mean", "scale", "control"):
            np.testing.assert_array_equal(getattr(model, name), getattr(frozen, name))
        scores = _metrics(validation, model.score, a, b)
        if seed == INITIALIZATION and (
            _fingerprint(model) != _fingerprint(frozen)
            or scores != json.loads(EXPORT.read_bytes())["metrics"]["network"]
        ):
            raise ValueError("First refit did not reproduce the frozen model and validation scores")
        print(seed, scores, flush=True)
        yield {
            "training_seed": seed,
            "sha256": _fingerprint(model),
            "validation": scores,
            "layers": _parameters(model),
        }


def _run(task):
    fit, seed, model = task
    return {"training_seed": fit, **play("holdout", seed, "net", network=model)}


def rollouts(models, workers):
    frozen = load_network()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fit in models:
            model = _restore(fit["layers"], frozen)
            jobs = ((fit["training_seed"], s, model) for s in STREAMS)
            yield from pool.map(_run, jobs, chunksize=4)


def _verify_validation(models, workers):
    frozen = load_network()
    calibration = json.loads(EXPORT.read_bytes())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        validation = [item for batch in pool.map(_trajectory, VALID) for item in batch]
    for fit in models:
        net = _restore(fit["layers"], frozen)
        metrics = _metrics(
            validation, net.score, calibration["target_scale"], calibration["target_offset"]
        )
        for name, value in metrics.items():
            np.testing.assert_allclose(value, fit["validation"][name], rtol=1e-9)


def _write(rows, path):
    with path.open("w", encoding="ascii", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read(path):
    with path.open(encoding="ascii", newline="") as f:
        return [{k: v if k in STRINGS else int(v) for k, v in row.items()} for row in csv.DictReader(f)]


def summarize(rows, models):
    reference = load_group(REFERENCE, "holdout")
    frozen = load_network()
    groups = {fit: {} for fit in FITS}
    if [m["training_seed"] for m in models] != list(FITS):
        raise ValueError("Unexpected training seeds")
    for row in rows:
        fit, seed = row["training_seed"], row["seed"]
        if fit not in FITS or seed not in STREAMS or seed in groups[fit]:
            raise ValueError("Unpaired or duplicate replay")
        if (
            row["condition"] != "net"
            or row["outcome"] not in ("finish", "timeout", "topout")
            or not 0 < row["ticks"] <= CAP
            or (row["outcome"] == "finish") != (40 <= row["lines"] <= 43)
            or row["presses"] != row["shifts"] + row["turns"] + row["drops"]
            or row["pieces"] != row["drops"] + row["natural"]
        ):
            raise ValueError("Invalid replay")
        groups[fit][seed] = {k: v for k, v in row.items() if k != "training_seed"}
    if groups[INITIALIZATION] != reference["net"]:
        raise ValueError("Original holdout trajectory mismatch")
    if len(set(m["sha256"] for m in models)) != len(FITS):
        raise ValueError("Duplicate model")
    if models[0]["validation"] != json.loads(EXPORT.read_bytes())["metrics"]["network"]:
        raise ValueError("Validation mismatch")
    summaries = []
    for fit in models:
        model = _restore(fit["layers"], frozen)
        if _fingerprint(model) != fit["sha256"] or (
            fit["training_seed"] == INITIALIZATION and _fingerprint(model) != _fingerprint(frozen)
        ):
            raise ValueError("Model fingerprint mismatch")
        records = groups[fit["training_seed"]]
        contrast = paired(records, reference["ols"])
        summaries.append(
            {
                "training_seed": fit["training_seed"],
                "finishes": sum(r["outcome"] == "finish" for r in records.values()),
                "vs_ols_seconds": contrast,
            }
        )

    # Coupled resampling keeps every refit together on its common piece stream.
    def ticks(row):
        return row["ticks"] if row["outcome"] == "finish" else CAP

    times = np.array([[ticks(groups[fit][s]) for fit in FITS] for s in STREAMS])
    deltas = times - np.array([ticks(reference["ols"][s]) for s in STREAMS])[:, None]
    idx = np.random.default_rng(407).integers(COUNT, size=(10000, COUNT))

    def pooled(difference):
        means = difference.mean(axis=1) / TICK_RATE
        ci = np.percentile(np.median(means[idx], axis=1), [2.5, 97.5])
        return dict(
            median_stream_mean_capped_delta=round(float(np.median(means)), 6),
            conditional_ci=[round(float(v), 6) for v in ci],
        )

    return dict(
        fits=summaries,
        streams=COUNT,
        additional_trials=COUNT * (len(FITS) - 1),
        **pooled(deltas),
        vs_original_linear=pooled(
            times - np.array([ticks(reference["d3"][s]) for s in STREAMS])[:, None]
        ),
        all_faster=int((deltas < 0).all(axis=1).sum()),
        all_slower=int((deltas > 0).all(axis=1).sum()),
        signs_disagree=int(((deltas < 0).any(axis=1) & (deltas > 0).any(axis=1)).sum()),
    )


def report(path, models):
    csv_path = path / "refits.csv"
    return {
        "hashes": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (REFERENCE, EXPORT, csv_path)
        },
        "summary": summarize(_read(csv_path), models),
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true", help="retrain five models and replay 500 trials")
    group.add_argument(
        "--replay", action="store_true", help="replay all frozen models without training"
    )
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--output", type=Path, default=Path("runs/study/refits"))
    args = parser.parse_args()
    if args.train:
        models = list(_fit_all(args.workers))
        rows = list(rollouts(models, args.workers))
        summarize(rows, models)
        args.output.mkdir(exist_ok=True, parents=True)
        _write(rows, args.output / "refits.csv")
        document = report(args.output, models)
        (args.output / "refits.json").write_bytes(
            (json.dumps(document, indent=2, allow_nan=False) + "\n").encode()
        )
    else:
        document = json.loads((DATA / "refits.json").read_bytes())
        models = document["models"]
        if report(DATA, models) != document:
            raise SystemExit("Published refit estimates or source hashes differ")
        if args.replay:
            _verify_validation(models, args.workers)
            if list(rollouts(models, args.workers)) != _read(DATA / "refits.csv"):
                raise SystemExit("Refit replay mismatch")
    print(json.dumps(document["summary"], indent=2))


if __name__ == "__main__":
    main()
