"""A training-only stochastic latent dynamics model fitted to self-play transitions."""

import torch
from torch import nn
from torch.nn import functional as F


class LatentPlanner(nn.Module):
    def __init__(self, hidden_size, action_count):
        super().__init__()
        self.action_count = action_count
        self.action_embedding = nn.Embedding(action_count, 16)
        self.trunk = nn.Sequential(nn.Linear(hidden_size + 16, hidden_size), nn.SiLU())
        self.dynamics = nn.Linear(hidden_size, 2 * hidden_size)
        self.reward = nn.Linear(hidden_size, 1)
        self.terminal = nn.Linear(hidden_size, 1)
        self.value = nn.Linear(hidden_size, 1)

    def _transition(self, state, actions):
        x = self.trunk(torch.cat((state, self.action_embedding(actions)), -1))
        delta, log_std = self.dynamics(x).chunk(2, dim=-1)
        mean = (state + delta).clamp(-1, 1)
        return mean, log_std.clamp(-5, 0), self.reward(x).squeeze(-1), self.terminal(x).squeeze(-1)

    def loss(self, state, actions, rewards, dones, next_state, next_values):
        mean, log_std, predicted_reward, done_logits = self._transition(state, actions)
        alive = 1 - dones.float()
        # Ignore the observation and bootstrap value after an episode boundary.
        residual = (next_state - mean) * (-log_std).exp()
        nll = (0.5 * residual.square() + log_std).mean(-1)
        value_error = F.smooth_l1_loss(
            self.value(next_state).squeeze(-1), next_values, reduction="none"
        )
        dynamics_loss = ((nll + value_error) * alive).sum() / alive.sum().clamp_min(1)
        return (
            dynamics_loss
            + F.smooth_l1_loss(predicted_reward, rewards)
            + F.binary_cross_entropy_with_logits(done_logits, dones.float())
        )

    @torch.no_grad()
    def _teacher(self, state, logits, horizon=4, candidates=12, futures=2):
        batch = len(state)
        # Mix in exploration so a low-prior first action can enter the search.
        prior = 0.8 * logits.softmax(-1) + 0.2 / self.action_count
        sequences = torch.multinomial(prior, candidates * horizon, replacement=True)
        sequences = sequences.reshape(batch, candidates, horizon)
        z = state[:, None, None, :].expand(-1, candidates, futures, -1)
        weight = z.new_ones(z.shape[:-1])
        score = torch.zeros_like(weight)
        for actions in sequences.unbind(-1):
            mean, log_std, reward, done_logit = self._transition(
                z, actions.unsqueeze(-1).expand(-1, -1, futures)
            )
            score += weight * reward
            weight = weight * 0.99 * torch.sigmoid(-done_logit)
            z = (mean + log_std.exp() * torch.randn_like(mean)).clamp(-1, 1)
        score += weight * self.value(z).squeeze(-1)
        preference = (score.mean(-1) / 0.25).softmax(-1)
        target = torch.zeros_like(logits)
        return target.scatter_add_(1, sequences[:, :, 0], preference)

    def distillation_loss(self, state, logits):
        # Bound planning memory independently of PPO minibatch size.
        target = torch.cat(
            [self._teacher(s, p) for s, p in zip(state.split(64), logits.detach().split(64))]
        )
        return -(target * logits.log_softmax(-1)).sum(-1).mean()
