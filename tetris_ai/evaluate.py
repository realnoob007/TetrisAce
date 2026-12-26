"""Play held-out paired games at identical decision rates and input delays."""

import argparse
import json
import math
from collections import deque
from pathlib import Path

from .arena import TICK_RATE, Arena, read_hud, read_pieces, read_spins


def measure_game(candidate, opponent, seed, side, max_ticks, stride, delay, scenario="opening"):
    arena = Arena(seed, max_ticks=max_ticks, scenario=scenario)
    seats = (candidate, opponent) if side == 0 else (opponent, candidate)
    memory = [None, None]
    waiting = deque([(0, 0)] * delay)
    requested = [0, 0]
    held = (0, 0)
    presses = 0
    for tick in range(max_ticks):
        if tick % stride == 0:
            for i, policy in enumerate(seats):
                requested[i], memory[i] = policy.act(arena.observe(i), memory[i])
        waiting.append(tuple(requested))
        applied = waiting.popleft()
        presses += (applied[side] & ~held[side]).bit_count()
        arena.step(*applied)
        held = applied
        screen = arena.observe(side)
        lines, outcome = read_hud(screen)
        if outcome is not None:
            return dict(
                seed=seed,
                side=side,
                ticks=tick + 1,
                outcome=outcome,
                pieces=read_pieces(screen),
                lines=lines,
                presses=presses,
                spins=read_spins(screen),
            )
    raise RuntimeError("Arena reached its tick limit without a visible result")


def summarize(games):
    # Mirrored games on the same seed are correlated. Bound the win rate using
    # independent seed groups, not individual games, as the sampling units.
    by_seed = {}
    for game in games:
        by_seed.setdefault(game["seed"], []).append(game["outcome"] == 1)
    win_rate = sum(sum(wins) / len(wins) for wins in by_seed.values()) / len(by_seed)
    radius = math.sqrt(math.log(2 / 0.05) / (2 * len(by_seed)))
    wins = sum(g["outcome"] == 1 for g in games)
    draws = sum(g["outcome"] == 0 for g in games)
    pieces = sum(g["pieces"] for g in games)
    presses = sum(g["presses"] for g in games)
    seconds = sum(g["ticks"] for g in games) / TICK_RATE
    spins = sum(g["spins"] for g in games)
    return dict(
        games=len(games),
        wins=wins,
        draws=draws,
        losses=len(games) - wins - draws,
        win_rate=win_rate,
        win_rate_ci95=[max(0.0, win_rate - radius), min(1.0, win_rate + radius)],
        mean_match_score=(wins + draws / 2) / len(games),
        lines=sum(g["lines"] for g in games),
        t_spin_clears=spins,
        games_with_t_spin=sum(g["spins"] > 0 for g in games),
        pieces_per_second=pieces / seconds,
        presses_per_piece=presses / pieces if pieces else None,
    )


class RandomPolicy:
    def __init__(self, seed):
        from .learning import RandomOpponent

        self.opponent = RandomOpponent(seed)

    def act(self, frame, hidden=None):
        return self.opponent.act(frame), None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--opponent", type=Path, help="Frozen checkpoint (default: seeded random keys)")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--first-seed", type=int, default=1_000_000)
    p.add_argument("--max-ticks", type=int, default=3600)
    p.add_argument("--stride", type=int, default=1, help="Ticks per policy decision, both sides")
    p.add_argument("--delay", type=int, default=0, help="Extra ticks before key delivery, both sides")
    p.add_argument(
        "--scenario", choices=("opening", "danger", "garbage", "tspin", "all"), default="opening"
    )
    p.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if min(args.seeds, args.max_ticks, args.stride) < 1 or args.delay < 0:
        p.error("seeds, max-ticks and stride must be positive, delay must be nonnegative")
    from .learning import load_policy

    candidate = load_policy(args.checkpoint, args.device)
    rival = load_policy(args.opponent, args.device) if args.opponent else None
    if getattr(candidate, "observation", None) or (rival and getattr(rival, "observation", None)):
        p.error("Policies with a custom observation layout cannot be evaluated on the local RGB arena")
    scenarios = ["opening", "danger", "garbage", "tspin"] if args.scenario == "all" else [args.scenario]
    report = {
        "checkpoint": str(args.checkpoint),
        "opponent": str(args.opponent or "seeded_random"),
        "stride": args.stride,
        "delay": args.delay,
        "max_ticks": args.max_ticks,
        "results": {},
    }
    for scenario in scenarios:
        games = []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            for side in (0, 1):
                games.append(
                    measure_game(
                        candidate,
                        rival or RandomPolicy(seed),
                        seed,
                        side,
                        args.max_ticks,
                        args.stride,
                        args.delay,
                        scenario,
                    )
                )
        report["results"][scenario] = {"summary": summarize(games), "games": games}
    result = json.dumps(report, indent=2)
    print(result)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
