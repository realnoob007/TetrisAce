"""Recompute the 40L report from paired trials and audit the frozen inputs."""

import argparse
import csv
import hashlib
import json
import re
from statistics import median

import numpy as np

from .arena import TICK_RATE
from .sprint_study import CAP, PROFILE
from .sprint_transfer import read_rows, summarize
from .sprint_trials import DATA, GROUPS, condition, play

FROZEN = DATA / "results.json"
STRINGS = {"outcome", "condition", "trajectory"}


def load_group(path, group):
    start, size, conditions = GROUPS[group]
    result = {name: {} for name in conditions}
    with path.open(encoding="ascii", newline="") as f:
        for raw in csv.DictReader(f):
            row = {k: v if k in STRINGS else int(v) for k, v in raw.items()}
            key, seed = row["condition"], row["seed"]
            if key not in result or seed in result[key] or seed not in range(start, start + size):
                raise ValueError(f"Invalid schedule at {group} {seed} {key}")
            cfg = condition(key)
            outcome = row["outcome"]
            if (
                outcome not in ("finish", "timeout", "topout")
                or (outcome == "finish") != (40 <= row["lines"] <= 43)
                or row["lines"] > 43
                or (outcome == "timeout" and row["ticks"] != CAP)
                or any(v < 0 for k, v in row.items() if k not in STRINGS)
                or not 0 < row["ticks"] <= CAP
                or row["errors"] > row["pieces"]
                or row["blackouts"] > row["unparsed"]
                or row["unparsed"] > row["ticks"]
                or row["drops"] + row["natural"] != row["pieces"]
                or row["presses"] != row["drops"] + row["shifts"] + row["turns"]
                or (cfg.mode == "serial" and row["combined"])
                or (cfg.fault not in ("blind", "noisy") and row["blackouts"])
                or (cfg.fault not in ("loss", "noisy", "p1", "p3") and row["lost_shifts"])
                or (cfg.fault not in ("p1", "p3") and row.get("lost_turns", 0))
                or not re.fullmatch("[a-f0-9]{64}", row["trajectory"])
            ):
                raise ValueError(f"Invalid accounting at {group} {seed} {key}")
            if group in ("profile", "realtime"):
                if (
                    row["plan_max_ns"] < row["plan_p95_ns"]
                    or row["plans_ns"] < row["plan_max_ns"]
                    or row["reads_ns"] <= 0
                    or row["missed"] > row["ticks"]
                    or (row["wall_ns"] > 0) != (group == "realtime")
                    or (group == "profile" and row["missed"])
                ):
                    raise ValueError("Invalid timing")
            result[key][seed] = row
    if any(len(records) != size for records in result.values()):
        raise ValueError(f"Missing pair in {group}")
    return result


def seconds(row):
    return row.get("wall_ns", 0) / 1e9 or row["ticks"] / TICK_RATE


def interval(bootstrap):
    return [round(float(x), 6) for x in np.percentile(bootstrap, [2.5, 97.5])]


def metrics(records):
    rows = [records[k] for k in sorted(records)]
    ok = [r for r in rows if r["outcome"] == "finish"]
    result = dict(
        n=len(rows),
        finish=len(ok),
        topout=sum(r["outcome"] == "topout" for r in rows),
        timeout=sum(r["outcome"] == "timeout" for r in rows),
        seconds=round(median(map(seconds, ok)), 6) if ok else None,
        median_pieces=median(r["pieces"] for r in ok) if ok else None,
        median_presses=median(r["presses"] for r in ok) if ok else None,
        error_runs=sum(r["errors"] > 0 for r in rows),
    )
    for key in (
        "pieces",
        "errors",
        "shifts",
        "turns",
        "drops",
        "presses",
        "unparsed",
        "blackouts",
        "lost_shifts",
        "natural",
        "combined",
        "plans",
        "ticks",
    ):
        result[key] = sum(r[key] for r in rows)
    if "lost_turns" in rows[0]:
        result["lost_turns"] = sum(r["lost_turns"] for r in rows)
    if result["errors"]:
        idx = np.random.default_rng(407).integers(len(rows), size=(10000, len(rows)))
        errors = np.array([r["errors"] for r in rows])[idx].sum(axis=1)
        locks = np.array([r["pieces"] for r in rows])[idx].sum(axis=1)
        result["error_pct_ci"] = interval(100 * errors / locks)
    if "plans_ns" in rows[0]:
        missed = sum(r["missed"] for r in rows)
        result.update(
            missed=missed,
            mean_read_ms=round(sum(r["reads_ns"] for r in rows) / (result["ticks"] - missed) / 1e6, 6),
            mean_plan_ms=round(sum(r["plans_ns"] for r in rows) / result["plans"] / 1e6, 6),
            median_plan_p95_ms=round(median(r["plan_p95_ns"] for r in rows) / 1e6, 6),
            worst_plan_ms=max(r["plan_max_ns"] for r in rows) / 1e6,
            mean_work_ms=round(
                sum(r["plans_ns"] + r["reads_ns"] + r["controls_ns"] for r in rows) / len(rows) / 1e6, 6
            ),
        )
    return result


def paired(a, b):
    """Effect of A relative to B, over complete pairs. Keep failures in a sensitivity estimate."""
    if not a or a.keys() != b.keys():
        raise ValueError("Unmatched seeds")
    common = [k for k in sorted(a) if a[k]["outcome"] == b[k]["outcome"] == "finish"]

    def penalize(row):
        return seconds(row) if row["outcome"] == "finish" else CAP / TICK_RATE

    result = dict(
        n=len(common),
        identical=sum(a[k]["trajectory"] == b[k]["trajectory"] for k in a),
        capped_delta=round(median(penalize(a[k]) - penalize(b[k]) for k in a), 6),
    )
    if common:
        delta = np.array([seconds(a[k]) - seconds(b[k]) for k in common])
        idx = np.random.default_rng(407).integers(len(common), size=(10000, len(common)))
        result.update(
            delta=round(float(np.median(delta)), 6),
            interval=interval(np.median(delta[idx], axis=1)),
            faster=int((delta < 0).sum()),
            tied=int((delta == 0).sum()),
            slower=int((delta > 0).sum()),
            mean_delta=round(float(delta.mean()), 6),
        )
    return result


def compute():
    files = [DATA / f"{name}.csv" for name in GROUPS] + [
        DATA / "network.json",
        DATA / "transfer.csv",
        PROFILE,
    ]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    data = {k: load_group(DATA / f"{k}.csv", k) for k in GROUPS}
    sets = {
        "main": {**data["depth"], **data["scoring"], **data["motion"]},
        **{k: data[k] for k in ("holdout", "practice", "profile", "realtime", "stress")},
    }
    result = {"sha256": hashes, "transfer": summarize(read_rows())}
    traces = {}
    for cfg in ("p1-parallel", "p1-batch"):
        rows = []
        if play("stress", 660073, cfg, trace=rows) != data["stress"][cfg][660073]:
            raise ValueError("Failed to reconstruct the stress trace")
        traces[cfg] = rows
    result["trace_660073"] = traces
    for group, records in sets.items():
        summary = {name: metrics(rows) for name, rows in records.items()}
        baseline = "parallel" if group == "stress" else "d3"
        comparisons = [(key, baseline) for key in records if key != baseline]
        for a, b in (
            ("d3", "d1"),
            ("exact5", "sample5"),
            ("exact7", "sample7"),
            ("exact14", "sample14"),
            ("p1-batch", "p1-parallel"),
            ("p3-batch", "p3-parallel"),
            ("p3-batch", "batch"),
            ("p1-batch", "batch"),
            ("net", "ols"),
            ("exact14", "exact7"),
            ("sample14", "sample7"),
            ("batch", "parallel"),
            ("noisy-parallel", "noisy-d3"),
            ("noisy-batch", "noisy-parallel"),
            ("noisy-batch", "batch"),
            ("noisy-batch", "loss-batch"),
            ("blind-batch", "batch"),
        ):
            if a in records and b in records and (a, b) not in comparisons:
                comparisons.append((a, b))
        effects = {f"{a}-{b}": paired(records[a], records[b]) for a, b in comparisons}
        result[group] = dict(arms=summary, pairs=effects)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="replace the public summary after review")
    args = parser.parse_args()
    results = compute()
    if args.freeze:
        FROZEN.write_bytes((json.dumps(results, indent=2, allow_nan=False) + "\n").encode())
    if json.loads(FROZEN.read_bytes()) != results:
        raise SystemExit("40L data or estimates differ from the reviewed summary")
    print("Verified all scheduled trials, input hashes, aggregate metrics and paired intervals.")


if __name__ == "__main__":
    main()
