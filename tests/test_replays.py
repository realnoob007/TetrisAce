from pathlib import Path

import numpy as np
import pytest

from tetris_ai.arena import HARD, LEFT
from tetris_ai.learning import Policy
from tetris_ai.selfplay import Matches


def test_replay_records_all_slots_and_survives_restart(tmp_path):
    from tetris_ai.replays import ReplayWriter, open_reader, replay_steps

    boards = Matches(Policy(), 2, 4, 3, 1, 0, solo=True)
    with boards.arenas:

        def advance(mask):
            return boards.advance(
                boards.frames(), [boards.action_masks.index(mask)] * 2, None, 1.0, 0.3
            )[0]

        advance(LEFT)
        with ReplayWriter(tmp_path, boards.matches, 1, 1, 4, None) as writer:
            boards.recorder = writer
            run_id = writer.run_id
            received = [advance(HARD)[0]]
            writer.commit(2)
        with ReplayWriter(tmp_path, boards.matches, 2, 1, 4, run_id) as writer:
            assert writer.run_id == run_id
            boards.recorder = writer
            received += [advance(0)[0], advance(HARD)[0]]
            writer.commit(4)
            advance(LEFT)
            writer.commit(5)
        with open_reader(tmp_path / (run_id + ".sqlite3")) as db:
            games = db.execute("SELECT id, steps, finished FROM games ORDER BY id").fetchall()
            assert [(r["steps"], r["finished"]) for r in games] == [(4, 1), (4, 1), (1, 0), (1, 0)]
            recording = list(replay_steps(db, games[0]["id"]))
            assert [s["mask"] for s, frame in recording] == [LEFT, HARD, 0, HARD]
            assert recording[0][0]["reward"] is None
            assert [s["reward"] for s, frame in recording[1:]] == pytest.approx(received)
            assert recording[-1][0]["locked"] and recording[-1][0]["ended"]
            assert recording[1][0]["released"] == ["left"]
            assert all(frame.shape == (64, 64, 3) for _, frame in recording)
            last = list(replay_steps(db, games[2]["id"]))[-1][1]
            np.testing.assert_array_equal(last, boards.frames()[0])
        with ReplayWriter(tmp_path, boards.matches, 4, 1, 4, run_id) as branch:
            assert branch.run_id != run_id
            assert Path(tmp_path, run_id + ".sqlite3").is_file()
