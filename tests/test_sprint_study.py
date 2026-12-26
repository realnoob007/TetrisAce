"""Reproduce a subset of the RGB-only study and validate the published pairing."""

import csv
from dataclasses import asdict
from pathlib import Path

import pytest

from docs.benchmarks.sprint_stats import analyze
from tetris_ai.sprint_study import paired, play, summarize

DATA = Path("docs/benchmarks/sprint.csv")


def test_sprint_playback_matches_frozen_rows():
    with DATA.open(newline="", encoding="utf8") as f:
        data = list(csv.DictReader(f))
    trials = paired(0)
    assert [{k: str(v) for k, v in asdict(row).items()} for row in trials] == data[:3]
    assert len(summarize(trials)) == 3
    with pytest.raises(ValueError, match="unpaired"):
        summarize(trials[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        summarize(trials + trials)


def test_timeout_is_counted_and_invalid_preview_count_is_rejected():
    assert play(0, 0, limit=1).outcome == "timeout"
    with pytest.raises(ValueError, match="previews"):
        play(0, 3)


def test_reported_effect_is_paired():
    effect = analyze(DATA)[2, 0]
    assert effect["faster"] == 85 and effect["tied"] == 3 and effect["slower"] == 12
    assert effect["seconds"] == pytest.approx(-1.05)
    assert effect["interval"] == pytest.approx([-40 / 30, -22 / 30])
