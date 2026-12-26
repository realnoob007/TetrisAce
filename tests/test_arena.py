import unittest

import numpy as np


class ArenaTests(unittest.TestCase):
    def setUp(self):
        from tetris_ai import arena

        self.module = arena
        self.game = arena.Arena(42)

    def test_symmetric_views_and_reproducibility(self):
        other = self.module.Arena(42)
        for action in [0, 8, 1, 1, 32, 0, 64, 0, 16, 2, 4]:
            self.game.step(action, action)
            other.step(action, action)
            frame = self.game.observe(0)
            self.assertEqual(frame.shape, (64, 96, 3))
            self.assertEqual(frame.dtype, np.uint8)
            np.testing.assert_array_equal(frame, self.game.observe(1))
            np.testing.assert_array_equal(frame, other.observe(0))

    def test_hard_drop_needs_release(self):
        for action, count in [(0, 0), (32, 1), (32, 1), (0, 1), (32, 2)]:
            self.game.step(action, 0)
            self.assertEqual(self.module.read_pieces(self.game.observe(0)), count)
            self.assertEqual(self.module.read_pieces(self.game.observe(1)), 0)

    def test_bags_and_hold_limit(self):
        player = self.game._players[0]
        first = player.kind
        self.game.step(64, 0)
        second = player.kind
        self.assertEqual(player.hold, first)
        self.game.step(0, 0)
        self.game.step(64, 0)
        self.assertEqual((player.hold, player.kind), (first, second))
        drawn = [first, second]
        for _ in range(5):
            self.game.step(32, 0)
            drawn.append(player.kind)
            self.game.step(0, 0)
        self.assertEqual(len(set(drawn)), 7)
        self.game.step(64, 0)
        self.assertEqual(player.kind, first)

    def test_gravity_and_lock_delay(self):
        player = self.game._players[0]
        y = player.y
        for _ in range(15):
            self.game.step(0, 0)
        self.assertEqual(player.y, y + 1)
        while player.fits(player.x, player.y + 1, player.rotation):
            self.game.step(4, 0)
        self.assertEqual(self.module.read_pieces(self.game.observe(0)), 0)
        for _ in range(15):
            self.game.step(0, 0)
        self.assertEqual(self.module.read_pieces(self.game.observe(0)), 1)

    def test_i_wall_kick_uses_two_columns(self):
        player = self.game._players[0]
        player.kind, player.rotation, player.x, player.y = "I", 1, -2, 6
        self.game.step(16, 0)
        self.assertEqual((player.rotation, player.x), (0, 0))

    def prepare_tetris(self, player):
        player.board[-4:] = 8
        player.board[-4:, 4] = 0
        player.kind, player.rotation, player.x, player.y = "I", 1, 2, 2

    def test_four_line_clear_sends_four_garbage_rows(self):
        first, second = self.game._players
        self.prepare_tetris(first)
        self.game.step(32, 0)
        self.assertEqual(self.module.read_hud(self.game.observe(0)), (4, None))
        self.game.step(0, 32)
        self.assertTrue(np.all((second.board[-4:] == 8).sum(axis=1) == 9))

    def test_simultaneous_equal_attacks_cancel(self):
        for player in self.game._players:
            self.prepare_tetris(player)
        self.game.step(32, 32)
        self.game.step(0, 0)
        self.game.step(32, 32)
        for player in self.game._players:
            self.assertFalse((player.board == 8).any())

    def test_queued_garbage_can_be_canceled(self):
        first, second = self.game._players
        self.prepare_tetris(first)
        self.game.step(32, 0)
        self.prepare_tetris(second)
        self.game.step(0, 32)
        self.game.step(0, 0)
        self.game.step(32, 32)
        for player in self.game._players:
            self.assertFalse((player.board == 8).any())

    def test_topout_result_is_visible_to_both_sides(self):
        for _ in range(30):
            self.game.step(32, 0)
            self.game.step(0, 0)
        for side, expected in [(0, -1), (1, 1)]:
            self.assertEqual(self.module.read_hud(self.game.observe(side))[1], expected)

    def test_timeout_draw_is_visible_and_stable(self):
        game = self.module.Arena(0, max_ticks=1)
        self.assertEqual(self.module.read_hud(game.observe(0)), (0, None))
        game.step(0, 0)
        frame = game.observe(0)
        self.assertEqual(self.module.read_hud(frame), (0, 0))
        game.step(32, 32)
        np.testing.assert_array_equal(game.observe(0), frame)

    def test_danger_starts_high_and_seeded_on_both_sides(self):
        game = self.module.Arena(11, scenario="danger")
        view = game.observe(0)
        np.testing.assert_array_equal(view, game.observe(1))
        np.testing.assert_array_equal(view, self.module.Arena(11, scenario="danger").observe(0))
        self.assertFalse(np.array_equal(view, self.module.Arena(12, scenario="danger").observe(0)))
        first = game._players[0]
        occupied = first.board.any(axis=1)
        self.assertGreaterEqual(occupied.sum(), 14)
        self.assertLessEqual(occupied.sum(), 18)
        self.assertFalse(np.all(first.board, axis=1).any())
        self.assertEqual(self.module.read_hud(view), (0, None))
        self.assertEqual(self.module.read_pieces(view), 0)

    def test_garbage_scenario_has_incoming_rows_at_first_lock(self):
        game = self.module.Arena(11, scenario="garbage")
        np.testing.assert_array_equal(game.observe(0), game.observe(1))
        opening = self.module.Arena(11)
        self.assertFalse(np.array_equal(game.observe(0), opening.observe(0)))
        game.step(32, 0)
        self.assertGreaterEqual(((game._players[0].board == 8).sum(axis=1) == 9).sum(), 4)

    def test_das_repeats_after_initial_delay(self):
        player = self.game._players[0]
        start = player.x
        for i in range(5):
            self.game.step(1, 0)
            self.assertEqual(player.x, start - 1)
        self.game.step(1, 0)
        self.assertEqual(player.x, start - 2)

    def test_simultaneous_topout_is_a_draw(self):
        for _ in range(30):
            self.game.step(32, 32)
            self.game.step(0, 0)
        for side in (0, 1):
            self.assertEqual(self.module.read_hud(self.game.observe(side))[1], 0)

    def test_three_corner_spin_single_double_triple_send_two_four_six(self):
        # A T in the overhang kicks left one and down two into the cavity.
        # Extra holes at column eight control how many of the rows clear.
        for lines, sent in [(1, 2), (2, 4), (3, 6)]:
            with self.subTest(lines=lines):
                game = self.module.Arena(31)
                player, opponent = game._players
                player.kind, player.rotation, player.x, player.y = "T", 0, 4, 16
                player.board[16, 4] = 8
                player.board[18:21] = 8
                player.board[18:21, 4] = 0
                player.board[19, 5] = 0
                player.board[18 : 21 - lines, 8] = 0
                player.board[21, 4] = 8
                self.assertTrue(player.fits(4, 16, 0))
                game.step(8 | 32, 0)
                self.assertEqual(self.module.read_hud(game.observe(0)), (lines, None))
                self.assertEqual(len(opponent.garbage), sent)

    def test_traveling_hard_drop_invalidates_airborne_rotation(self):
        first, second = self.game._players
        first.kind, first.rotation, first.x, first.y = "T", 0, 3, 16
        first.board[19, 3] = 8
        first.board[20] = 8
        first.board[20, 4:6] = 0
        first.board[21, [3, 5]] = 8
        self.game.step(8 | 32, 0)
        self.assertEqual(self.module.read_hud(self.game.observe(0)), (1, None))
        self.assertEqual(len(second.garbage), 0)

    def prepare_single(self, player):
        player.board[-1] = 8
        player.board[-1, 3:7] = 0
        player.kind, player.rotation, player.x, player.y = "I", 0, 3, 2

    def test_back_to_back_quads_survive_empty_lock_and_end_on_single(self):
        first, second = self.game._players
        for setup, sent in [
            (self.prepare_tetris, 4),
            (None, 0),
            (self.prepare_tetris, 5),
            (self.prepare_single, 0),
            (None, 0),
            (self.prepare_tetris, 4),
        ]:
            self.game.step(0, 0)
            first.board.fill(0)
            if setup:
                setup(first)
            before = len(second.garbage)
            self.game.step(32, 0)
            self.assertEqual(len(second.garbage) - before, sent)

    def test_consecutive_single_bonus_caps_and_resets_on_empty_lock(self):
        first, second = self.game._players
        for sent in [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]:
            self.game.step(0, 0)
            self.prepare_single(first)
            before = len(second.garbage)
            self.game.step(32, 0)
            self.assertEqual(len(second.garbage) - before, sent)
        self.game.step(0, 0)
        self.game.step(32, 0)
        self.game.step(0, 0)
        first.board.fill(0)
        self.prepare_single(first)
        before = len(second.garbage)
        self.game.step(32, 0)
        self.assertEqual(len(second.garbage), before)


if __name__ == "__main__":
    unittest.main()
