"""Fit landing values by cross-entropy policy search on fresh seven-bag games."""

import argparse
from pathlib import Path

import numpy as np

from .arena import _TILES, HEIGHT, WIDTH
from .landing_policy import select_landing
from .opening_course import landing_features
from .ppo import save_atomic


def fitness(weights, seeds, pieces=70):
    returns = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        queue = [kind for _ in range((pieces + 8) // 7) for kind in rng.permutation(list(_TILES))]
        board = np.zeros((HEIGHT, WIDTH), dtype=bool)
        value = 0.0
        drought = 0
        for t in range(pieces):
            kind = queue[t]
            index = select_landing(board, kind, queue[t + 1 : t + 3], weights)
            children, features, legal = landing_features(board[None], kind)
            if not legal[index]:
                value -= 20
                break
            lines, neg_holes, _, _, neg_peak, _ = features[index]
            drought = 0 if lines else drought + 1
            value += lines + 0.5 * (lines > 0) - 0.04 * max(0, drought - 10)
            board = children[index]
        value += 0.15 * neg_holes + 0.12 * neg_peak
        returns.append(value)
    return np.mean(returns) + 0.5 * min(returns)


def fit(directory, generations=4, seed=915574):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.glob("landing-*.pt")):
        raise FileExistsError(
            "Choose a fresh training directory to preserve the saved landing policies."
        )
    rng = np.random.default_rng(seed)
    mean, spread = np.zeros(6), np.ones(6)
    for epoch in range(generations):
        candidates = rng.normal(mean, spread, (10, 6))
        seeds = rng.integers(2**40, 2**41, 4)
        scores = [fitness(np.exp(c), seeds) for c in candidates]
        elite = candidates[np.argsort(scores)[-3:]]
        mean = 0.25 * mean + 0.75 * elite.mean(0)
        spread = np.maximum(0.20, 0.25 * spread + 0.75 * elite.std(0))
        save_atomic(
            dict(
                format="landing-value-v1",
                update=epoch + 1,
                weights=np.exp(mean).tolist(),
                seed=seed,
                training_score=float(max(scores)),
            ),
            directory / f"landing-{epoch + 1}.pt",
        )
        print(f"generation {epoch + 1}: training objective {max(scores):.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fit(parser.parse_args().directory)
