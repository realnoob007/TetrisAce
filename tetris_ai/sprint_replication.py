"""Run the fixed 200-stream replication or verify the archived estimates."""

import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .arena import TICK_RATE
from .sprint_net import EXPORT, load_network
from .sprint_repeats import FITS, _fingerprint, _restore
from .sprint_results import STRINGS
from .sprint_study import CAP, PROFILE
from .sprint_trials import DATA, play

STREAMS = range(670000, 670200)
ARMS = ("d3", "ols", *(str(fit) for fit in FITS))
PLAN = DATA / "replication.md"
REFITS = DATA / "refits.json"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    return {
        "protocol_sha256": hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "inputs": {path.name: _digest(path) for path in (PROFILE, EXPORT, REFITS)},
    }


@lru_cache(maxsize=1)
def networks():
    data = json.loads(REFITS.read_bytes())
    frozen = load_network()
    nets = {}
    for fit in data["models"]:
        net = _restore(fit["layers"], frozen)
        if _fingerprint(net) != fit["sha256"]:
            raise ValueError("Changed model")
        nets[str(fit["training_seed"])] = net
    if tuple(nets) != ARMS[2:]:
        raise ValueError("Unexpected training seeds")
    return nets


def block(seed):
    nets = networks()
    return [
        {"arm": arm, **play("holdout", seed, "net" if arm in nets else arm, network=nets.get(arm))}
        for arm in ARMS
    ]


def sign_probability(faster, slower):
    n = faster + slower
    k = min(faster, slower)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def contrast(differences, bootstrap):
    # Keep integers in units of one fifth of a tick until computing estimates.
    faster = int((differences < 0).sum())
    slower = int((differences > 0).sum())
    seconds = differences / (len(FITS) * TICK_RATE)
    limits = np.percentile(np.median(seconds[bootstrap], axis=1), [2.5, 97.5])
    return dict(
        median_seconds=round(float(np.median(seconds)), 6),
        ci95=[round(float(v), 6) for v in limits],
        faster=faster,
        tied=len(differences) - faster - slower,
        slower=slower,
        p_sign=sign_probability(faster, slower),
    )


def holm(pair):
    first, second = sorted(pair, key=lambda x: x["p_sign"])
    first["p_holm"] = min(1.0, 2 * first["p_sign"])
    second["p_holm"] = max(first["p_holm"], second["p_sign"])


def summarize(rows):
    groups = {k: {} for k in ARMS}
    for row in rows:
        arm, seed = row["arm"], row["seed"]
        if arm not in groups or seed not in STREAMS or seed in groups[arm]:
            raise ValueError("Invalid schedule")
        if (
            row["condition"] != ("net" if arm in ARMS[2:] else arm)
            or row["outcome"] not in ("finish", "topout", "timeout")
            or (row["outcome"] == "finish") != (40 <= row["lines"] <= 43)
            or (row["outcome"] == "timeout" and row["ticks"] != CAP)
            or not 0 < row["ticks"] <= CAP
            or row["presses"] != row["shifts"] + row["turns"] + row["drops"]
            or row["pieces"] != row["drops"] + row["natural"]
            or row["combined"]
            or row["lost_shifts"]
            or row["blackouts"]
        ):
            raise ValueError("Invalid replication trial")
        groups[arm][seed] = row
    if any(len(rows) != len(STREAMS) for rows in groups.values()):
        raise ValueError("Incomplete replication")
    ticks = {}
    arms = {}
    for arm, records in groups.items():
        ticks[arm] = np.array(
            [records[s]["ticks"] if records[s]["outcome"] == "finish" else CAP for s in STREAMS]
        )
        arms[arm] = {
            outcome: sum(r["outcome"] == outcome for r in records.values())
            for outcome in ("finish", "topout", "timeout")
        }
        arms[arm]["median_capped_seconds"] = round(float(np.median(ticks[arm])) / TICK_RATE, 6)
        arms[arm]["errors"] = sum(r["errors"] for r in records.values())
        if arm in ARMS[2:]:
            for ref in ("ols", "d3"):
                arms[arm][f"vs_{ref}_seconds"] = round(
                    float(np.median(ticks[arm] - ticks[ref])) / TICK_RATE, 6
                )
    n = len(STREAMS)
    bootstrap = np.random.default_rng(670).integers(n, size=(10000, n))
    total = sum(ticks[arm] for arm in ARMS[2:])
    comparisons = {ref: contrast(total - len(FITS) * ticks[ref], bootstrap) for ref in ("ols", "d3")}
    holm(comparisons.values())
    return {"streams": n, "trials": len(ARMS) * n, "comparisons": comparisons, "arms": arms}


def report(out):
    path = out / "replication.csv"
    with path.open(encoding="ascii", newline="") as f:
        rows = [
            {k: v if k in STRINGS or k == "arm" else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    return {**inputs(), "trials_sha256": _digest(path), **summarize(rows)}


def _save(path, doc):
    path.write_bytes((json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    frozen = inputs()
    path = out / "replication.json"
    _save(path, frozen)
    print("Protocol digest written before simulation", frozen["protocol_sha256"], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(block, STREAMS) for row in batch]
    with (out / "replication.csv").open("w", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    doc = report(out)
    if frozen != inputs():
        raise ValueError("Protocol or input changed during simulation")
    _save(path, doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/study/replication"))
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    if args.run:
        doc = run(args.output, args.workers)
    else:
        doc = report(DATA)
        if doc != json.loads((DATA / "replication.json").read_bytes()):
            raise SystemExit("Replication data or estimates changed")
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
