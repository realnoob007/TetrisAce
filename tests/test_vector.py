import pickle

import numpy as np
import pytest

from tetris_ai.vector import ArenaBatch, _worker_apply


@pytest.mark.parametrize("workers", [0, 2])
def test_reset_and_replay_recreate_the_rendered_match(workers):
    with ArenaBatch([7, 8, 9], 50, workers) as batch:
        initial = batch.frames()
        first = batch.step([32, 1, 0], [1, 0, 0])
        second = batch.step([0, 8, 2], [0, 0, 0])
        batch.reset_at({0: 7})
        np.testing.assert_array_equal(batch.frames()[:, 0], initial[:, 0])
        batch.replay_at({0: [(32, 1), (0, 0)]})
        np.testing.assert_array_equal(batch.frames(), second)
        assert not np.array_equal(first, second)


def test_worker_sends_only_an_ack_and_previous_snapshots_stay_independent():
    with ArenaBatch([7, 8], 50, 2) as batch:
        original = batch.frames()
        backup = original.copy()
        reply = batch.pools[0].submit(_worker_apply, "observe", {0: None}).result()
        assert len(pickle.dumps(reply)) < 128
        next_frame = batch.step([32, 64], [0, 1])
        after_untouched = next_frame[:, 1].copy()
        batch.reset_at({0: 15})
        np.testing.assert_array_equal(batch.frames()[:, 1], after_untouched)
        np.testing.assert_array_equal(original, backup)
        assert not np.shares_memory(original, next_frame)
