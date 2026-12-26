"""Batch CPU arenas with pixel observations and optional scalar lock feedback."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .arena import HARD, Arena
from .placement import drop_lines


class _Shard:
    def __init__(self, seeds, max_ticks, solo=False):
        self.max_ticks = max_ticks
        self.solo = solo
        self.arenas = {i: self.new_arena(seed) for i, seed in seeds.items()}

    def new_arena(self, start):
        seed, scenario = start if isinstance(start, tuple) else (start, "opening")
        return Arena(seed, max_ticks=self.max_ticks, scenario=scenario, solo=self.solo)

    def apply(self, op, items, pixels):
        rewards = []
        for i, value in items.items():
            if op == "reset":
                self.arenas[i] = self.new_arena(value)
            arena = self.arenas[i]
            if op in ("step", "timed_step"):
                opportunity = signal = 0
                if op == "timed_step":
                    player = arena._players[0]
                    player.projections["projected_line_weight"] = 0.2
                    can_press = not (player.previous_keys & HARD)
                    opportunity = drop_lines(player) if can_press else 0
                arena.step(*value)
                if len(value) == 3:
                    player = arena._players[value[2]]
                    if op == "timed_step":
                        if opportunity:
                            signal = 1
                        elif (
                            can_press
                            and not player.placement_settled
                            and not value[0] & HARD
                            and drop_lines(player)
                        ):
                            signal = -1  # Actual move reached a clear from a near miss.
                    if player.placement_reward or player.placement_settled or signal:
                        rewards.append(
                            (i, player.placement_reward, player.placement_settled, opportunity, signal)
                        )
            elif op == "replay":
                for masks in value:
                    arena.step(*masks)
            pixels[0, i] = arena.observe(0)
            if not self.solo:
                pixels[1, i] = arena.observe(1)
        return rewards


_shard = None
_worker_pixels = None


def _start_worker(seeds, max_ticks, shared, shape):
    global _shard, _worker_pixels
    _shard = _Shard(seeds, max_ticks, solo=shape[0] == 1)
    _worker_pixels = np.frombuffer(shared, dtype=np.uint8).reshape(shape)


def _worker_apply(op, items):
    return _shard.apply(op, items, _worker_pixels)


class ArenaBatch:
    def __init__(self, seeds, max_ticks, workers=0, solo=False):
        seeds = list(seeds)
        if not seeds or workers < 0:
            raise ValueError("provide at least one seed and a nonnegative worker count")
        self.count = len(seeds)
        self.placement_rewards = np.zeros(self.count)
        self.placement_settled = np.zeros(self.count, dtype=bool)
        self.ready_lines = np.zeros(self.count, dtype=np.int8)
        self.drop_signal = np.zeros(self.count, dtype=np.int8)
        self._pixels = np.empty(
            (1 if solo else 2, self.count, 64, 64 if solo else 96, 3), dtype=np.uint8
        )
        self.pools = []
        self.local = None
        self._transfer = None
        try:
            if workers:
                count = min(workers, self.count)
                context = mp.get_context("spawn")
                shared = context.RawArray("B", self._pixels.size)
                self._transfer = np.frombuffer(shared, dtype=np.uint8).reshape(self._pixels.shape)
                for offset in range(count):
                    group = {i: seeds[i] for i in range(offset, self.count, count)}
                    self.pools.append(
                        ProcessPoolExecutor(
                            1,
                            mp_context=context,
                            initializer=_start_worker,
                            initargs=(group, max_ticks, shared, self._pixels.shape),
                        )
                    )
            else:
                self.local = _Shard(dict(enumerate(seeds)), max_ticks, solo)
            self._update("observe", dict.fromkeys(range(self.count)))
        except BaseException:
            self.close()
            raise

    def _update(self, op, items):
        if not items:
            return
        if any(i < 0 or i >= self.count for i in items):
            raise IndexError("invalid arena index")
        complete = len(items) == self.count
        if self.local is not None:
            pixels = np.empty_like(self._pixels) if complete else self._pixels.copy()
            updates = [self.local.apply(op, items, pixels)]
        else:
            groups = [{} for _ in self.pools]
            for i, value in items.items():
                groups[i % len(groups)][i] = value
            tasks = [
                pool.submit(_worker_apply, op, group)
                for pool, group in zip(self.pools, groups)
                if group
            ]
            # Shards write disjoint arena slots. Join every writer before
            # publishing a detached snapshot retained by rollout consumers.
            updates = [task.result() for task in tasks]
            if complete:
                pixels = self._transfer.copy()
            else:
                pixels = self._pixels.copy()
                for i in items:
                    pixels[:, i] = self._transfer[:, i]
        self._pixels = pixels
        if op in ("step", "timed_step"):
            self.placement_rewards.fill(0.0)
            self.placement_settled.fill(False)
            self.ready_lines.fill(0)
            self.drop_signal.fill(0)
            for group in updates:
                for index, score, settled, opportunity, signal in group:
                    self.placement_rewards[index] = score
                    self.placement_settled[index] = settled
                    self.ready_lines[index] = opportunity
                    self.drop_signal[index] = signal

    def frames(self):
        return self._pixels

    def step(self, masks0, masks1, scoring_sides=None):
        if len(masks0) != self.count or len(masks1) != self.count:
            raise ValueError("supply one key mask per side per arena")
        moves = zip(masks0, masks1)
        if scoring_sides is not None:
            if len(scoring_sides) != self.count or any(side not in (0, 1) for side in scoring_sides):
                raise ValueError("supply one learner side per arena")
            moves = zip(masks0, masks1, scoring_sides)
        self._update("step", dict(enumerate(moves)))
        return self.frames()

    def reset_at(self, seeds):
        self._update("reset", seeds)

    def step_solo(self, masks, train_clear_timing=False):
        if len(masks) != self.count:
            raise ValueError("supply one action per solo board")
        self._update(
            "timed_step" if train_clear_timing else "step",
            {i: (mask, None, 0) for i, mask in enumerate(masks)},
        )
        return self.frames()

    def replay_at(self, traces):
        self._update("replay", traces)

    def close(self):
        for pool in self.pools:
            pool.shutdown(wait=True, cancel_futures=True)
        self.pools.clear()
        self._transfer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
