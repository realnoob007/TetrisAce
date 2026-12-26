"""Seeded match scheduling and batched pixel-only opponent inference."""

import random
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.distributions import Categorical

from .arena import HARD, read_hud, read_pieces, read_spins
from .learning import HIDDEN_SIZE, RandomOpponent
from .vector import ArenaBatch


@dataclass
class Match:
    seed: int
    side: int
    opponent: str | None
    moves: list = field(default_factory=list)
    scenario: str = "opening"
    action_credit: float = 0.0
    best_clear: int = 0
    delay: int = 0

    def timing_reward(self, ready, cleared, spins, settled, hard_press):
        if ready > self.best_clear:
            self.best_clear, self.delay = ready, 0
        if not settled:
            if self.best_clear:
                self.delay += 1
            return 0.0
        bonus = 0.0
        if hard_press and cleared:
            delay = 0 if cleared > self.best_clear or spins else self.delay
            bonus = 0.9 / (1 + delay / 4)
        elif self.best_clear and not cleared:
            bonus = -0.35
        self.best_clear = self.delay = 0
        return bonus


class League:
    def __init__(self, policy, capacity, rng):
        self.current = policy
        self.capacity = capacity
        self.rng = rng
        self.history = []
        self.models = {}
        self.scores = {}  # learner points and games against each checkpoint

    def snapshot(self, update, active):
        key = str(update)
        self.models[key] = deepcopy(self.current).eval().requires_grad_(False)
        self.history = (self.history + [key])[-self.capacity :]
        self.scores[key] = [0.0, 0]
        for old in set(self.models) - set(active) - set(self.history):
            del self.models[old], self.scores[old]

    def choose(self):
        p = self.rng.random()
        if p < 0.15:
            return "random"
        if p < 0.6 or not self.history:
            return "current"
        if p < 0.85:
            return self.rng.choice(self.history)
        # Beta(1,1) prior regularizes success rates for untested opponents.
        return min(self.history, key=lambda k: (self.scores[k][0] + 1) / (self.scores[k][1] + 2))

    def record(self, opponent, outcome):
        if opponent in self.scores:
            self.scores[opponent][0] += (1 + outcome) / 2
            self.scores[opponent][1] += 1

    def state(self):
        return dict(
            history=self.history,
            scores=self.scores,
            models={k: model.state_dict() for k, model in self.models.items()},
        )

    def restore(self, state):
        self.history, self.scores = state["history"], state["scores"]
        for key, weights in state["models"].items():
            model = deepcopy(self.current).eval().requires_grad_(False)
            model.load_state_dict(weights)
            self.models[key] = model


class Matches:
    def __init__(
        self,
        policy,
        envs,
        max_ticks,
        seed,
        pool_size,
        workers,
        practice_probability=0.0,
        spin_practice_fraction=0.0,
        solo=False,
        reward_discount=1.0,
        train_clear_timing=False,
    ):
        self.device = policy.actor.weight.device
        self.rng = random.Random(seed)
        self.action_masks = policy.action_masks
        self.solo = solo
        self.train_clear_timing = train_clear_timing
        self.recorder = None
        self.reward_discount = reward_discount
        if not solo:
            self.random_opponent = RandomOpponent(seed + 1, self.action_masks)
            self.league = League(policy, pool_size, self.rng)
        self.practice_probability = practice_probability
        self.spin_practice_fraction = spin_practice_fraction
        self.matches = [self.new_match() for _ in range(envs)]
        self.arenas = ArenaBatch(
            [(m.seed, m.scenario) for m in self.matches], max_ticks, workers=workers, solo=solo
        )
        self.hidden = torch.zeros(envs, HIDDEN_SIZE, device=self.device)
        self.previous = torch.zeros(envs, dtype=torch.long, device=self.device)
        if not solo:
            self.other_hidden = torch.zeros_like(self.hidden)
            self.other_previous = torch.zeros_like(self.previous)

    def new_match(self):
        seed = self.rng.randrange(2**32)
        practice = self.practice_probability and self.rng.random() < self.practice_probability
        scenario = "opening"
        if practice:
            spin = self.spin_practice_fraction and self.rng.random() < self.spin_practice_fraction
            scenario = "tspin" if spin else "practice"
        if self.solo:
            return Match(seed, 0, None, scenario=scenario)
        return Match(seed, self.rng.randrange(2), self.league.choose(), scenario=scenario)

    def frames(self, opponent=False):
        if self.solo:
            return self.arenas.frames()[0]
        sides = [m.side ^ int(opponent) for m in self.matches]
        return self.arenas.frames()[sides, np.arange(len(sides))]

    @torch.no_grad()
    def other_masks(self):
        frames = self.frames(opponent=True)
        groups = defaultdict(list)
        result = [0] * len(frames)
        for i, match in enumerate(self.matches):
            if match.opponent == "random":
                result[i] = self.random_opponent.act(frames[i])
            else:
                groups[match.opponent].append(i)
        for key, indices in groups.items():
            model = self.league.current if key == "current" else self.league.models[key]
            pixels = torch.as_tensor(frames[indices], device=self.device)
            logits, _, hidden = model(pixels, self.other_hidden[indices], self.other_previous[indices])
            choices = Categorical(logits=logits).sample()
            self.other_hidden[indices] = hidden.float()
            self.other_previous[indices] = choices
            for i, action in zip(indices, choices.tolist()):
                result[i] = self.action_masks[action]
        return result

    def advance(self, frames, actions, other_masks, shaping, spin_bonus):
        rewards, terminal, outcomes = [], [], []
        metrics = dict(
            lines=0, practice_steps=0, practice_lines=0, tspin_practice_steps=0, spin_clears=0
        )
        if self.solo:
            masks = [self.action_masks[action] for action in actions]
            for match, mask in zip(self.matches, masks):
                match.moves.append(mask)
            after = self.arenas.step_solo(masks, self.train_clear_timing)
        else:
            moves = []
            for match, action, other in zip(self.matches, actions, other_masks):
                pair = (self.action_masks[action], other)
                if match.side:
                    pair = pair[::-1]
                match.moves.append(pair)
                moves.append(pair)
            side0, side1 = zip(*moves)
            after = self.arenas.step(side0, side1, [m.side for m in self.matches])
        metrics.update(placement_reward=0.0, positive_key_steps=0, negative_key_steps=0)
        if self.train_clear_timing:
            metrics.update(
                clear_timing_reward=0.0, hard_drop_clears=0, ready_steps=0, immediate_clears=0
            )
        resets = {}
        for i, match in enumerate(self.matches):
            screen = after[match.side, i]
            lines, outcome = read_hud(screen)
            previous_lines, _ = read_hud(frames[i])
            cleared = lines - previous_lines
            spins = read_spins(screen) - read_spins(frames[i]) if cleared else 0
            metrics["lines"] += cleared
            metrics["spin_clears"] += spins
            if match.scenario != "opening":
                metrics["practice_steps"] += 1
                metrics["practice_lines"] += cleared
                metrics["tspin_practice_steps"] += int(match.scenario == "tspin")
            placement = float(self.arenas.placement_rewards[i])
            if self.arenas.placement_settled[i]:
                placement -= match.action_credit
                match.action_credit = 0.0
            else:
                match.action_credit += placement
                # Potential shaping at the same discount used by PPO. Reversing
                # a move or waiting to settle its credit cannot earn a surplus.
                placement -= (1 - self.reward_discount) * match.action_credit
                metrics["positive_key_steps"] += int(placement > 0)
                metrics["negative_key_steps"] += int(placement < 0)
            metrics["placement_reward"] += shaping * placement
            reward = shaping * (cleared + placement) + spin_bonus * spins
            if self.train_clear_timing:
                ready = int(self.arenas.ready_lines[i])
                hard_press = bool(
                    masks[i] & HARD and not (len(match.moves) > 1 and match.moves[-2] & HARD)
                )
                timing = match.timing_reward(
                    ready, cleared, spins, self.arenas.placement_settled[i], hard_press
                )
                reward += timing
                metrics["clear_timing_reward"] += timing
                metrics["hard_drop_clears"] += int(hard_press and cleared > 0)
                metrics["ready_steps"] += int(ready > 0)
                metrics["immediate_clears"] += int(ready > 0 and hard_press and cleared > 0)
            terminal.append(outcome is not None)
            if self.recorder is not None:
                locked = self.arenas.placement_settled[i] and (
                    outcome is None or read_pieces(screen) != read_pieces(frames[i])
                )
                self.recorder.append(i, match, reward, cleared, spins, locked, outcome is not None)
            if outcome is not None:
                if self.solo:
                    metrics["episodes"] = metrics.get("episodes", 0) + 1
                else:
                    outcomes.append(outcome)
                    self.league.record(match.opponent, outcome)
                self.matches[i] = self.new_match()
                resets[i] = (self.matches[i].seed, self.matches[i].scenario)
            rewards.append(reward)
        if resets:
            self.arenas.reset_at(resets)
        if self.recorder is not None:
            self.recorder.tick += 1
        return rewards, terminal, outcomes, metrics

    def state(self):
        if self.solo:
            return dict(
                boards=[
                    (m.seed, bytes(m.moves) if m.moves else [], m.scenario, m.action_credit)
                    for m in self.matches
                ],
                clear_timing=[(m.best_clear, m.delay) for m in self.matches],
                rng=self.rng.getstate(),
                hidden=self.hidden,
                previous=self.previous,
            )
        # Restore public simulator behavior by replaying the active keyboard traces.
        return dict(
            matches=[
                (m.seed, m.side, m.opponent, m.moves, m.scenario, m.action_credit) for m in self.matches
            ],
            rng=self.rng.getstate(),
            random_rng=self.random_opponent.rng.getstate(),
            hidden=self.hidden,
            previous=self.previous,
            other_hidden=self.other_hidden,
            other_previous=self.other_previous,
            league=self.league.state(),
        )

    def restore(self, state):
        if self.solo:
            self.matches = [
                Match(seed, 0, None, list(moves), scenario, credit)
                for seed, moves, scenario, credit in state["boards"]
            ]
            for match, timing in zip(self.matches, state.get("clear_timing", ())):
                match.best_clear, match.delay = timing
            self.arenas.reset_at({i: (m.seed, m.scenario) for i, m in enumerate(self.matches)})
            self.arenas.replay_at(
                {i: [(mask,) for mask in m.moves] for i, m in enumerate(self.matches) if m.moves}
            )
            self.rng.setstate(state["rng"])
            self.hidden = state["hidden"].to(self.device)
            self.previous = state["previous"].to(self.device)
            return
        self.league.restore(state["league"])
        self.matches = [Match(*row) for row in state["matches"]]
        self.arenas.reset_at({i: (m.seed, m.scenario) for i, m in enumerate(self.matches)})
        self.arenas.replay_at({i: m.moves for i, m in enumerate(self.matches) if m.moves})
        self.rng.setstate(state["rng"])
        self.random_opponent.rng.setstate(state["random_rng"])
        for name in ("hidden", "previous", "other_hidden", "other_previous"):
            setattr(self, name, state[name].to(self.device))
