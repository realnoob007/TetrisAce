"""Check the five refits without requiring the training stack."""

import json

import pytest

from tetris_ai.sprint_repeats import (
    DATA,
    FITS,
    _read,
    _restore,
    _run,
    load_network,
    report,
    summarize,
)


def test_refits_validate_and_reproduce_their_first_stream():
    doc = json.loads((DATA / "refits.json").read_bytes())
    assert report(DATA, doc["models"]) == doc
    summary = doc["summary"]
    assert summary["streams"] == 100 and summary["additional_trials"] == 400
    assert [row["finishes"] for row in summary["fits"]] == [100] * len(FITS)
    assert summary["median_stream_mean_capped_delta"] == pytest.approx(-0.183333)
    assert summary["conditional_ci"] == [-0.26, -0.073333]
    assert summary["vs_original_linear"]["conditional_ci"] == [-0.253333, 0.06]
    first = {r["training_seed"]: r for r in _read(DATA / "refits.csv") if r["seed"] == 630000}
    for fit in doc["models"]:
        model = _restore(fit["layers"], load_network())
        seed = fit["training_seed"]
        assert _run((seed, 630000, model)) == first[seed]


def test_changed_parameters_or_incomplete_pairs_are_rejected():
    models = json.loads((DATA / "refits.json").read_bytes())["models"]
    rows = _read(DATA / "refits.csv")
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[-1]], models)
    with pytest.raises(ValueError, match="Unmatched"):
        summarize(rows[:-1], models)
    with pytest.raises(ValueError, match="Original holdout"):
        summarize([dict(rows[0], ticks=300)] + rows[1:], models)
    models[-1]["layers"][0]["bias"][0] += 0.2
    with pytest.raises(ValueError, match="fingerprint"):
        summarize(rows, models)
