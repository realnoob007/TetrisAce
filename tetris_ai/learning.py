"""Pixel policy and common inference API for training and keyboard play."""

import json
import math
import random
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Stable checkpoint order. Bits represent held keys for one simulator tick.
LEGACY_MASKS = tuple(
    movement | rotation | drop
    for drop in (0, 4, 32)
    for rotation in (0, 8, 16)
    for movement in (0, 1, 2)
) + (64, 65, 66)
ACTION_MASKS = LEGACY_MASKS + tuple(
    128 | movement | drop for drop in (0, 4, 32) for movement in (0, 1, 2)
)
HIDDEN_SIZE = 128


class ValueCritic(nn.Linear):
    """Value head kept separate from the actor's gradient path.

    Subclassing ``Linear`` preserves the historical ``critic.weight`` and
    ``critic.bias`` checkpoint keys while giving callers a stable value-head
    type for explicit critic wiring.
    """

    def __init__(self, hidden_size=HIDDEN_SIZE):
        super().__init__(hidden_size, 1)

    def forward(self, hidden):
        return super().forward(hidden).squeeze(-1).float()


def resolve_device(name):
    if str(name) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class Policy(nn.Module):
    def __init__(self, action_masks=ACTION_MASKS):
        super().__init__()
        self.action_masks = tuple(action_masks)
        self.observation = None
        self.decision_hz = 30
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Sequential(nn.AdaptiveAvgPool2d((8, 12)), nn.Flatten()),
            nn.Linear(32 * 8 * 12, 128),
            nn.ReLU(),
        )
        self.action_embedding = nn.Embedding(len(self.action_masks), 16)
        self.memory = nn.GRUCell(144, HIDDEN_SIZE)
        self.actor = nn.Linear(HIDDEN_SIZE, len(self.action_masks))
        self.critic = ValueCritic(HIDDEN_SIZE)

    def encode(self, frames):
        pixels = frames.permute(0, 3, 1, 2).float().div(255.0)
        return self.encoder(pixels)

    def actor_from_features(self, features, hidden, previous_actions):
        embedded = self.action_embedding(previous_actions)
        hidden = self.memory(torch.cat((features, embedded), dim=1), hidden)
        return self.actor(hidden).float(), hidden

    def value(self, hidden):
        return self.critic(hidden)

    def from_features(self, features, hidden, previous_actions):
        logits, hidden = self.actor_from_features(features, hidden, previous_actions)
        return logits, self.value(hidden), hidden

    def forward(self, frames, hidden=None, previous_actions=None):
        if previous_actions is None:
            previous_actions = torch.zeros(len(frames), device=frames.device, dtype=torch.long)
        return self.from_features(self.encode(frames), hidden, previous_actions)

    @torch.no_grad()
    def act(self, frame, hidden=None, deterministic=True):
        device = self.actor.weight.device
        memory, prev = hidden if hidden is not None else (None, None)
        pixels = torch.as_tensor(np.ascontiguousarray(frame), device=device).unsqueeze(0)
        logits, _, memory = self(pixels, memory, prev)
        action = (
            logits.argmax(-1)
            if deterministic
            else torch.distributions.Categorical(logits=logits).sample()
        )
        return self.action_masks[action.item()], (memory, action)


def load_checkpoint(path):
    """Load a transparent classical policy or a tensor-only PyTorch checkpoint."""
    if isinstance(path, (str, Path)) and Path(path).suffix.lower() == ".json":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(state, dict)
            or not isinstance(state.get("format"), str)
            or not isinstance(state.get("weights"), list)
        ):
            raise ValueError("Expected a classical policy with a format and weights")
        width = 6 if state["format"] == "landing-value-v1" else 7
        if len(state["weights"]) != width or not all(
            type(value) in (int, float) and math.isfinite(value) for value in state["weights"]
        ):
            raise ValueError(f"Expected {width} finite numeric weights")
        return state
    # Older solo checkpoints encode an empty per-board key history as builtins.bytes.
    with torch.serialization.safe_globals([bytes]):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_policy(path, device="auto"):
    device = resolve_device(device)
    if device.type == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    state = load_checkpoint(path)
    if state.get("format") == "landing-value-v1":
        from .landing_policy import LandingPolicy

        return LandingPolicy(state["weights"], state["update"])
    if isinstance(state.get("format"), str):
        # Only local installations may provide adapters for additional formats.
        if find_spec("._local_policies", __package__) is None:
            raise ValueError("Unsupported classical policy format")
        return import_module("._local_policies", __package__).load_policy(state)
    if state.get("format") != 1 or tuple(state.get("action_masks", ())) not in (
        ACTION_MASKS,
        LEGACY_MASKS,
    ):
        raise ValueError("Incompatible policy checkpoint or action order")
    policy = Policy(state["action_masks"]).to(device)
    policy.load_state_dict(state["policy"])
    policy.observation = state.get("observation")
    policy.checkpoint_update = state.get("update", 0)
    policy.solo = state.get("config", {}).get("solo", False)
    policy.decision_hz = state.get("decision_hz", 30)
    return policy.eval()


def expand_policy(policy):
    """Keep learned action rows and initialize only newly available keys."""
    if policy.action_masks == ACTION_MASKS:
        return policy
    expanded = Policy().to(policy.actor.weight.device)
    old_weights = policy.state_dict()
    with torch.no_grad():
        for name, tensor in expanded.state_dict().items():
            old = old_weights[name]
            if tensor.shape == old.shape:
                tensor.copy_(old)
            else:
                tensor[: len(old)].copy_(old)
    expanded.observation = policy.observation
    expanded.decision_hz = policy.decision_hz
    return expanded


class RandomOpponent:
    """Seeded, observation-independent keyboard baseline."""

    def __init__(self, seed, action_masks=ACTION_MASKS):
        self.rng = random.Random(seed)
        self.action_masks = action_masks

    def act(self, frame):
        return self.rng.choice(self.action_masks)
