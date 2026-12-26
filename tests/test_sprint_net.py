"""Check the 40L distilled evaluator and its teacher independently of PyTorch."""

import hashlib
import json

import numpy as np
import pytest

from tetris_ai.opening_course import landing_features
from tetris_ai.sprint_net import (
    EXPORT,
    PROFILE,
    TRAIN,
    VALID,
    _calibrate,
    _hidden_product,
    _ols,
    _teacher,
    load_network,
)


def test_teacher_keeps_a_separate_continuation_for_every_root():
    board = np.zeros((20, 10), dtype=bool)
    board[-1, :6] = True
    weights = np.asarray(json.loads(PROFILE.read_bytes())["weights"])
    roots, features, scores = _teacher(board, "OIT", weights)
    assert len(scores) == 9
    for root, feature, actual in zip(roots, features, scores, strict=True):
        children, second, _ = landing_features(root[None], "I")
        values = second @ weights
        options = []
        for idx in np.argsort(-values, kind="stable")[:3]:
            _, third, _ = landing_features(children[[idx]], "T")
            options.append(values[idx] + 0.75 * max(third @ weights))
        assert actual == pytest.approx(feature @ weights + 0.75 * max(options))


def test_calibration_uses_training_scale_and_preserves_order():
    teacher = np.array([-15.0, -7.0, -10.0, -1.0])
    linear = np.array([-5.0, -2.0, -1.0, -0.5])
    a, b = _calibrate(teacher, linear)
    calibrated = a * teacher + b
    assert a > 0
    assert calibrated.mean() == pytest.approx(linear.mean())
    assert calibrated.std() == pytest.approx(linear.std())


def test_ols_control_estimates_bias_independently():
    x = np.vstack([np.zeros(6), np.eye(6)])
    y = x @ np.arange(1.0, 7.0) + 7.0
    np.testing.assert_allclose(_ols(x, y), np.arange(1.0, 8.0))
    model = load_network()
    np.testing.assert_allclose(model.ols(x), x @ model.control[:-1] + model.control[-1])


@pytest.mark.parametrize("rows", [0, 1, 9, 17, 34, 45, 85, 170])
def test_hidden_layer_preserves_reference_reduction_for_all_beam_sizes(rows):
    # All columns have the same mathematical dot product. In lane zero the
    # first 1 rounds away when added to 2**53, before lane one contributes -1.
    weights = np.zeros((24, 12))
    large = float(2**53)
    weights[0], weights[1], weights[8] = 1, -1, large
    result = _hidden_product(np.ones((rows, 24)), weights)
    expected = np.full((rows, 12), large)
    expected[:, 8:] -= 1
    np.testing.assert_array_equal(result, expected)


def test_frozen_network_is_batched_and_splits_are_disjoint():
    raw = json.loads(EXPORT.read_bytes())
    assert raw["linear_sha256"] == hashlib.sha256(PROFILE.read_bytes()).hexdigest()
    assert raw["training_seed_range_inclusive"] == [TRAIN[0], TRAIN[-1]]
    assert raw["validation_seed_range_inclusive"] == [VALID[0], VALID[-1]]
    assert set(TRAIN).isdisjoint(VALID)
    model = load_network()
    assert sum(w.size + b.size for w, b in model.layers) == 481
    _, features, _ = landing_features(np.zeros((1, 20, 10), dtype=bool), "T")
    scores = model.score(features)
    assert scores.shape == (len(features),)
    assert np.isfinite(scores).all() and np.ptp(scores) > 0
    np.testing.assert_allclose(scores, [model.score(row[None])[0] for row in features])
    with pytest.raises(ValueError, match="six"):
        model.score(np.zeros((2, 5)))


def test_bad_network_scaler_is_rejected(tmp_path):
    raw = json.loads(EXPORT.read_bytes())
    raw["scale"][0] = 0.0
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(raw), encoding="utf8")
    with pytest.raises(ValueError, match="scaling"):
        load_network(broken)
