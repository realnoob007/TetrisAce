"""Distil short continuations into a six-feature landing evaluator for the local 40L study."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .arena import HEIGHT, WIDTH, Arena
from .opening_course import _poses, landing_features
from .sprint_study import PROFILE

EXPORT = Path(__file__).resolve().parents[1] / "docs/benchmarks/40l/network.json"
TRAIN = range(610000, 610096)
VALID = range(619000, 619024)
INITIALIZATION = 618000
DISCOUNT = 0.75
BRANCHES = 3
FORMAT = "sprint-value-v1"


def _hidden_product(x, w):
    """Match the archived 24×12 layer's reduction order on AVX2 and AVX-512 BLAS."""
    # Odd row tails can give identical features different scores. Pad this layer
    # only, so the final matrix-vector product sees the original batch length.
    n = len(x)
    if n % 2:
        x = np.concatenate((x, x[-1:]))
    # The reference kernel accumulated the last four columns in eight lanes,
    # one per input index modulo eight. A one-ulp change can break a beam tie.
    head = x @ w[:, :8]
    inputs = x.reshape(len(x), 3, 8).transpose(2, 0, 1)
    weights = w[:, 8:].reshape(3, 8, 4).transpose(1, 0, 2)
    lanes = inputs @ weights
    pairs = lanes[::2] + lanes[1::2]
    halves = pairs[::2] + pairs[1::2]
    return np.concatenate((head, halves[0] + halves[1]), axis=1)[:n]


@dataclass(frozen=True)
class Network:
    mean: np.ndarray
    scale: np.ndarray
    layers: tuple
    control: np.ndarray

    def ols(self, features):
        """Linear control fitted to the same labelled rows, including a free intercept."""
        return np.asarray(features, dtype=np.float64) @ self.control[:-1] + self.control[-1]

    def score(self, features):
        """Batch scores in the linear evaluator's units, with higher scores preferred."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 6:
            raise ValueError("expected a batch of six landing features")
        x = (x - self.mean) / self.scale
        w, b = self.layers[0]
        x = np.maximum(x @ w + b, 0)
        w, b = self.layers[1]
        x = np.maximum(_hidden_product(x, w) + b, 0)
        w, b = self.layers[-1]
        return (x @ w + b).ravel()


def load_network(path=EXPORT):
    raw = json.loads(Path(path).read_bytes())
    if raw["format"] != FORMAT:
        raise ValueError("unknown 40L network format")
    mean, scale = np.asarray(raw["mean"]), np.asarray(raw["scale"])
    if mean.shape != (6,) or scale.shape != (6,) or (scale <= 0).any():
        raise ValueError("invalid feature scaling")
    layers = []
    for (d_in, d_out), layer in zip(((6, 24), (24, 12), (12, 1)), raw["layers"], strict=True):
        w, b = np.asarray(layer["weight"]), np.asarray(layer["bias"])
        if w.shape != (d_in, d_out) or b.shape != (d_out,):
            raise ValueError("invalid layer shape")
        layers.append((w, b))
    if not all(np.isfinite(x).all() for x in (mean, scale, *[x for pair in layers for x in pair])):
        raise ValueError("nonfinite network parameters")
    control = np.asarray(raw["ols"])
    if control.shape != (7,) or not np.isfinite(control).all():
        raise ValueError("invalid OLS coefficients")
    return Network(mean, scale, tuple(layers), control)


def _teacher(board, pieces, weights):
    """Give every root placement its own beam so pruned roots still get meaningful labels."""
    kind, second, third = pieces
    roots, features, legal = landing_features(board[None], kind)
    children, feats, valid = landing_features(roots, second)
    scores = np.where(valid, feats @ weights, -np.inf).reshape(len(roots), -1)
    choices = np.argsort(-scores, axis=1, kind="stable")[:, :BRANCHES]
    immediate = np.take_along_axis(scores, choices, axis=1)
    indices = choices + np.arange(len(roots))[:, None] * len(_poses(second)[0])
    _, feats, valid = landing_features(children[indices.ravel()], third)
    best = np.where(valid, feats @ weights, -np.inf).reshape(len(roots), BRANCHES, -1).max(2)
    value = features @ weights + DISCOUNT * (immediate + DISCOUNT * best).max(1)
    keep = legal & np.isfinite(value)
    return roots[keep], features[keep], value[keep]


def _trajectory(seed):
    player = Arena(seed, solo=True)._players[0]
    board = np.zeros((HEIGHT, WIDTH), dtype=bool)
    weights = np.asarray(json.loads(PROFILE.read_bytes())["weights"])
    samples = []
    lines = 0
    for turn in range(140):
        pieces = (player.kind, player.queue[0], player.queue[1])
        roots, features, scores = _teacher(board, pieces, weights)
        if not len(scores):
            break
        samples.append((features, scores))
        # Broaden the training distribution without changing any validation trajectory.
        rank = 2 if seed in TRAIN and turn % 8 == 7 and len(scores) >= 3 else 0
        winner = np.argsort(-scores, kind="stable")[rank]
        board = roots[winner]
        lines += int(features[winner, 0])
        if lines >= 40:
            break
        player.kind = player.draw()
    return samples


def _calibrate(values, linear):
    """One affine map estimated on training candidates only. Preserve all teacher rankings."""
    slope = linear.std() / values.std()
    return slope, linear.mean() - slope * values.mean()


def _ols(features, target):
    return np.linalg.lstsq(np.column_stack([features, np.ones(len(features))]), target, rcond=None)[0]


def _fit(features, target, *, seed=INITIALIZATION):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mean, scale = features.mean(0), features.std(0)
    x = torch.from_numpy((features - mean) / scale)
    y = torch.from_numpy((target - target.mean()) / target.std())
    model = nn.Sequential(
        nn.Linear(6, 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1)
    ).double()
    optim = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(20):
        for idx in torch.randperm(len(x)).split(1024):
            loss = (model(x[idx]).ravel() - y[idx]).square().mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    layers = [
        (layer.weight.detach().numpy().T, layer.bias.detach().numpy())
        for layer in model
        if isinstance(layer, nn.Linear)
    ]
    w, b = layers[-1]
    layers[-1] = (w * target.std(), b * target.std() + target.mean())
    # Use the same row-major layout as the JSON loader when comparing near-ties.
    packed = tuple((np.ascontiguousarray(w), b) for w, b in layers)
    return Network(mean, scale, packed, _ols(features, target))


def _metrics(samples, predict, a, b):
    errors, regrets = [], []
    for features, value in samples:
        score = predict(features)
        errors.extend((score - (a * value + b)) ** 2)
        regrets.append(a * (value.max() - value[score.argmax()]))
    return {
        "candidate_rmse": float(np.sqrt(np.mean(errors))),
        "teacher_top_hits": int(np.count_nonzero(np.asarray(regrets) <= 1e-10)),
        "mean_regret": float(np.mean(regrets)),
    }


def _dataset(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train_rows = [sample for batch in pool.map(_trajectory, TRAIN) for sample in batch]
        validation = [sample for batch in pool.map(_trajectory, VALID) for sample in batch]
    features, values = map(np.concatenate, zip(*train_rows))
    weights = np.asarray(json.loads(PROFILE.read_bytes())["weights"])
    a, b = _calibrate(values, features @ weights)
    return len(train_rows), features, a * values + b, validation, a, b, weights


def _evaluate(net, n_positions, features, validation, a, b, weights):
    return {
        "train_positions": n_positions,
        "train_candidates": len(features),
        "validation_positions": len(validation),
        "validation_candidates": sum(len(v) for _, v in validation),
        "linear": _metrics(validation, lambda x: x @ weights, a, b),
        "ols": _metrics(validation, net.ols, a, b),
        "network": _metrics(validation, net.score, a, b),
    }


def verify(workers):
    """Replay labels and compare a least-squares control fitted to the same training rows."""
    expected = json.loads(EXPORT.read_bytes())
    if expected["linear_sha256"] != hashlib.sha256(PROFILE.read_bytes()).hexdigest():
        raise ValueError("linear reference changed")
    n, x, y, validation, a, b, weights = _dataset(workers)
    net = load_network()
    np.testing.assert_allclose(net.control, _ols(x, y), rtol=1e-9)
    metrics = _evaluate(net, n, x, validation, a, b, weights)
    for key, value in metrics.items():
        if isinstance(value, dict):
            for metric, estimate in value.items():
                np.testing.assert_allclose(estimate, expected["metrics"][key][metric], rtol=1e-9)
        elif value != expected["metrics"][key]:
            raise ValueError(f"incorrect {key}")
    print(json.dumps(metrics, indent=2))


def train(workers, output):
    n, x, y, validation, a, b, weights = _dataset(workers)
    net = _fit(x, y)
    metrics = _evaluate(net, n, x, validation, a, b, weights)
    result = {
        "format": FORMAT,
        "linear_sha256": hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        "training_seed_range_inclusive": [TRAIN[0], TRAIN[-1]],
        "validation_seed_range_inclusive": [VALID[0], VALID[-1]],
        "initialization": INITIALIZATION,
        "target_scale": float(a),
        "target_offset": float(b),
        "metrics": metrics,
        "mean": net.mean.tolist(),
        "scale": net.scale.tolist(),
        "ols": net.control.tolist(),
        "layers": [{"weight": w.tolist(), "bias": b.tolist()} for w, b in net.layers],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("runs/study/network.json"))
    parser.add_argument(
        "--verify", action="store_true", help="rebuild labels and audit the frozen model"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.verify:
        verify(args.workers)
    else:
        train(args.workers, args.output)


if __name__ == "__main__":
    main()
