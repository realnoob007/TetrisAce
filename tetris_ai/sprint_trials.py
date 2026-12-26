"""Matched 40-line experiments. The evaluator owns all simulator access and clocks."""

import argparse
import csv
import hashlib
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .arena import _SHAPES, _SPAWN, CCW, CW, FLIP, HARD, HIDDEN, LEFT, RIGHT, TICK_RATE, Arena
from .landing_policy import Feedback, LandingPolicy, screen_pose, select_landing
from .opening_course import _poses, landing_features
from .sprint_study import CAP, PROFILE

WEIGHTS = np.asarray(json.loads(PROFILE.read_bytes())["weights"], dtype=float)
BASE = "d3"
DEPTH = ("d1", BASE, "exact5", "exact7", "exact14", "sample5", "sample7", "sample14")
NET = ("ols", "net", "mix")
MOTION = ("parallel", "batch", "noisy-d3", "noisy-parallel", "noisy-batch", "blind-batch", "loss-batch")
STRESS = tuple(f"p{rate}-{mode}" for rate in (1, 3) for mode in ("parallel", "batch"))
# Group schedules share only explicitly named baselines. One row per seed and condition.
GROUPS = {
    "depth": (620000, 100, DEPTH),
    "scoring": (620000, 100, NET),
    "motion": (620000, 100, MOTION),
    "profile": (650000, 13, DEPTH + NET + MOTION[:2]),
    "realtime": (
        650000,
        16,
        (BASE, "parallel", "batch", "noisy-d3", "noisy-parallel", "noisy-batch", "sample7", "sample14"),
    ),
    "holdout": (630000, 100, ("d1", BASE, *NET, "sample7", "parallel", "batch")),
    "practice": (631000, 100, ("d1", BASE, "batch")),
    "stress": (660000, 100, ("parallel", "batch", *STRESS)),
}
OUT = Path("runs/study/40l")
DATA = Path(__file__).resolve().parents[1] / "docs/benchmarks/40l"


@dataclass(frozen=True)
class Condition:
    depth: int = 3
    source: str = "visible"
    scorer: str = "linear"
    mode: str = "serial"
    fault: str = ""


def condition(name):
    if name in ("d1", "d3"):
        return Condition(int(name[1:]))
    if name in DEPTH:
        source = "exact" if name.startswith("exact") else "sample"
        return Condition(int(name[len(source) :]), source)
    if name in NET:
        return Condition(scorer=name)
    if name in MOTION or name in STRESS:
        fault, _, mode = name.rpartition("-")
        return Condition(mode="serial" if mode == BASE else mode, fault=fault)
    raise ValueError(f"Unknown condition {name}")


def sample_tail(history, previews, length):
    """Draw a single conditional continuation. No simulator seed or hidden queue."""
    known = history + list(previews)
    partial = known[(len(known) // 7) * 7 :]
    if len(set(partial)) != len(partial):
        raise ValueError("Inconsistent visible seven-bag history")
    # The same visible history gives nested samples for all three horizons.
    rng = random.Random("40L/" + "".join(known))
    tail = []
    while len(tail) < length:
        bag = [kind for kind in _SPAWN if kind not in partial]
        rng.shuffle(bag)
        tail.extend(bag)
        partial = []
    return tuple(tail[:length])


def exact_previews(player, length):
    """Privileged comparison only. Copy random state so the bag stream is untouched."""
    queue = list(player.queue)
    rng = random.Random(0)
    rng.setstate(player.rng.getstate())
    while len(queue) < length:
        bag = list(_SPAWN)
        rng.shuffle(bag)
        queue.extend(bag)
    return tuple(queue[:length])


@lru_cache(maxsize=1)
def _network():
    from .sprint_net import load_network

    return load_network()


class Planner:
    def __init__(self, cfg, *, network=None):
        self.cfg = cfg
        self.scorer = None
        if cfg.scorer != "linear":
            net = _network() if network is None else network
            self.scorer = {
                "net": net.score,
                "ols": net.ols,
                "mix": lambda x: 0.5 * (x @ WEIGHTS + net.score(x)),
            }[cfg.scorer]
        if cfg.mode != "serial":
            from .sprint_control import control

            self.control = control
        self.history = []
        self.state = None
        self.target = None

    def act(self, pose, extra=None):
        if pose is None:
            if self.state:
                self.state.previous_key = 0
            return 0
        board, kind, preview, left, rotation = pose
        sig = (board.tobytes(), kind, preview)
        cfg, state = self.cfg, self.state
        if state is None or state.signature != sig:
            self.history.append(kind)
            future = preview[: cfg.depth - 1]
            if cfg.source == "exact":
                if extra is None or extra[:2] != preview or len(extra) != cfg.depth - 1:
                    raise ValueError("Invalid privileged preview")
                future = extra
            elif cfg.source == "sample":
                future += sample_tail(self.history, preview, cfg.depth - 3)
            index = select_landing(board, kind, future, WEIGHTS, scorer=self.scorer)
            self.target = (board, kind, index)
            x, r = _poses(kind)[0][index]
            origin = x + min(dx for dx, _ in _SHAPES[kind][r])
            self.state = state = Feedback(sig, origin, r, state.previous_key if state else 0)
        if cfg.mode == "serial":
            return LandingPolicy.serial_key(state, left, rotation)
        return self.control(cfg.mode, state, kind, left, rotation)


def placement_matches(target, player):
    if target is None:
        return False
    board, kind, index = target
    after, _, valid = landing_features(board[None], kind)
    return bool(valid[index] and np.array_equal(after[index], player.board[HIDDEN:] != 0))


class Clock:
    """Count 30 Hz deadlines. A missed input slot advances the game with keys released."""

    def __init__(self):
        self.start = time.perf_counter_ns()

    def wait(self, ticks):
        deadline = self.start + ticks * 1_000_000_000 // TICK_RATE
        left = deadline - time.perf_counter_ns()
        if left > 0:
            time.sleep(left / 1e9)

    def elapsed(self):
        return time.perf_counter_ns() - self.start

    def due(self):
        return self.elapsed() * TICK_RATE // 1_000_000_000


def play(group, seed, name, *, limit=CAP, trace=None, network=None):
    cfg = condition(name)
    planner = Planner(cfg, network=network)
    arena = Arena(
        seed, solo=True, max_ticks=limit, scenario="practice" if group == "practice" else "opening"
    )
    p = arena._players[0]
    ticks = previous = presses = shifts = turns = drops = missed = unparsed = blackouts = 0
    failed = attempted = errors = natural = plans = combined = 0
    lost_turns = 0
    if name in STRESS:
        shift_rng = random.Random(f"shift/{seed}")
        turn_rng = random.Random(f"turn/{seed}")
        rate = int(cfg.fault[1:]) / 100
    path = hashlib.sha256()
    measure = group in ("profile", "realtime")
    reads, decisions, controls = [], [], []

    def audit_lock(hard):
        nonlocal errors, natural
        ok = placement_matches(planner.target, p)
        errors += not ok
        natural += not hard
        if trace is not None:
            occupied = p.board != 0
            heights = np.where(occupied.any(0), len(occupied) - occupied.argmax(0), 0)
            trace.append(
                dict(
                    piece=p.pieces,
                    tick=ticks,
                    lines=p.lines,
                    height=int(heights.max()),
                    holes=int(heights.sum() - occupied.sum()),
                    hard=hard,
                    matched=ok,
                    planned=planner.target is not None,
                )
            )
        planner.target = None
        path.update(p.board.tobytes())

    clock = Clock() if group == "realtime" else None
    while ticks < limit and p.lines < 40 and not p.dead:
        if clock:
            clock.wait(ticks)
        t0 = time.perf_counter_ns()
        frame = arena.observe(0)
        if cfg.fault in ("noisy", "blind") and (ticks + 1) % 37 == 0:
            frame.fill(0)
            blackouts += 1
        pose = screen_pose(frame)
        t1 = time.perf_counter_ns()
        unparsed += pose is None
        old = planner.state
        extra = exact_previews(p, cfg.depth - 1) if cfg.source == "exact" else None
        keys = planner.act(pose, extra)
        fresh = old is not planner.state
        plans += int(fresh)
        if measure:
            t2 = time.perf_counter_ns()
            reads.append(t1 - t0)
            (decisions if fresh else controls).append(t2 - t1)
        if clock:
            due = min(limit, clock.due())
            while ticks < due and not p.dead and p.lines < 40:
                count = p.pieces
                arena.step(0)
                ticks += 1
                missed += 1
                previous = 0
                if p.pieces != count:
                    audit_lock(False)
                    keys = 0
                    if planner.state:
                        planner.state.previous_key = 0
            if ticks >= limit or p.dead or p.lines >= 40:
                break
        if cfg.fault in ("noisy", "loss") and keys & (LEFT | RIGHT):
            attempted += 1
            if attempted % 31 == 0:
                keys &= ~(LEFT | RIGHT)
                failed += 1
        if name in STRESS:
            if keys & (LEFT | RIGHT) and shift_rng.random() < rate:
                keys &= ~(LEFT | RIGHT)
                failed += 1
            if keys & (CW | CCW | FLIP) and turn_rng.random() < rate:
                keys &= ~(CW | CCW | FLIP)
                lost_turns += 1
        down = keys & ~previous
        previous = keys
        presses += down.bit_count()
        combined += down.bit_count() > 1
        shifts += bool(down & (LEFT | RIGHT))
        turns += bool(down & (CW | CCW | FLIP))
        drops += bool(down & HARD)
        count = p.pieces
        arena.step(keys)
        ticks += 1
        if p.pieces != count:
            audit_lock(bool(down & HARD))
    if clock:
        clock.wait(ticks)
    elapsed = clock.elapsed() if clock else 0
    outcome = "finish" if p.lines >= 40 else "topout" if p.dead else "timeout"
    row = dict(
        seed=seed,
        condition=name,
        outcome=outcome,
        ticks=ticks,
        lines=p.lines,
        pieces=p.pieces,
        presses=presses,
        shifts=shifts,
        turns=turns,
        drops=drops,
        combined=combined,
        plans=plans,
        unparsed=unparsed,
        blackouts=blackouts,
        lost_shifts=failed,
        errors=errors,
        natural=natural,
        trajectory=path.hexdigest(),
    )
    if group == "stress":
        row["lost_turns"] = lost_turns
    if measure:
        row.update(
            wall_ns=elapsed,
            missed=missed,
            reads_ns=sum(reads),
            plans_ns=sum(decisions),
            controls_ns=sum(controls),
            plan_p95_ns=int(np.percentile(decisions, 95)) if decisions else 0,
            plan_max_ns=max(decisions, default=0),
        )
    return row


def block(task):
    group, seed, names = task
    # Rotate order on successive seeds to distribute warmup effects.
    start = (seed - GROUPS[group][0]) % len(names)
    return [play(group, seed, name) for name in names[start:] + names[:start]]


def run(group, workers, out, count=None):
    base, size, names = GROUPS[group]
    if count is not None and not 1 <= count <= size:
        raise ValueError("count must fit the seed block")
    if group == "profile" and workers != 1:
        raise ValueError("profile requires one worker")
    if group == "profile":
        for name in names:
            play("warmup", base - 1, name, limit=16)
    tasks = [(group, i, names) for i in range(base, base + (count or size))]
    if workers == 1:
        rows = [r for task in tasks for r in block(task)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = [r for items in pool.map(block, tasks) for r in items]
    rows.sort(key=lambda r: (r["seed"], names.index(r["condition"])))
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{group}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        group, len(rows), "trials,", sum(r["outcome"] == "finish" for r in rows), "finishes", flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--count", type=int)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    run(args.group, args.workers, args.out, args.count)


if __name__ == "__main__":
    main()
