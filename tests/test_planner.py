import torch

from tetris_ai.planner import LatentPlanner


def test_planner_learns_from_its_own_transitions_and_distils_to_actor():
    torch.manual_seed(3)
    model = LatentPlanner(8, 4)
    state = torch.randn(12, 8)
    actions = torch.arange(12) % 4
    loss = model.loss(state, actions, actions.float() / 4, actions == 0, -state, torch.ones(12))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    model.zero_grad(set_to_none=True)
    logits = torch.zeros(12, 4, requires_grad=True)
    model.distillation_loss(state, logits).backward()
    assert logits.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())


def test_terminal_transition_ignores_next_episode_state_and_value():
    torch.manual_seed(5)
    model = LatentPlanner(8, 4)
    state = torch.randn(4, 8)
    args = (state, torch.arange(4), torch.ones(4), torch.ones(4))
    loss1 = model.loss(*args, state, torch.ones(4))
    loss2 = model.loss(*args, state * 99, torch.full((4,), 99.0))
    torch.testing.assert_close(loss1, loss2)
