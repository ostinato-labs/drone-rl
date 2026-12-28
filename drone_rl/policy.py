"""Tianshou 0.5 PPO. Score each target with the same network, independent of slot order."""
import torch
from torch import nn
from tianshou.policy import PPOPolicy

from .env import ACTIONS, DRONE_DIM, N, TARGET_DIM

CONTEXT_DIM = DRONE_DIM + 2 * TARGET_DIM + len(ACTIONS) - N


def features(obs):
    targets = torch.as_tensor(obs["targets"], dtype=torch.float32)
    drone = torch.as_tensor(obs["drone"], dtype=torch.float32)
    mask = torch.as_tensor(obs["mask"], dtype=torch.bool)
    # Aggregate remaining targets and the one directly under the drone separately.
    available = targets[..., 3:4]
    remaining = (targets * available).mean(dim=1)
    here = (targets * (targets[..., 2:3] == 0)).sum(dim=1)
    context = torch.cat([drone, remaining, here, mask[:, N:].float()], dim=-1)
    return targets, context, mask


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = mlp(CONTEXT_DIM + TARGET_DIM, 1)
        self.operations = mlp(CONTEXT_DIM, len(ACTIONS) - N)

    def forward(self, obs, state=None, info=None):
        targets, context, mask = features(obs)
        repeated = context[:, None].expand(-1, N, -1)
        scores = self.score(torch.cat([targets, repeated], dim=-1)).squeeze(-1)
        logits = torch.cat([scores, self.operations(context)], dim=-1)
        return logits.masked_fill(~mask, -torch.inf).softmax(-1), state


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(CONTEXT_DIM, 1)

    def forward(self, obs):
        return self.net(features(obs)[1])


def make_policy(action_space):
    actor, critic = Actor(), Critic()
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=3e-4)
    return PPOPolicy(
        actor, critic, optimizer, torch.distributions.Categorical,
        action_space=action_space, action_scaling=False, deterministic_eval=True,
        discount_factor=.99, gae_lambda=.95, eps_clip=.2, ent_coef=.01,
        max_grad_norm=.5, reward_normalization=True,
    )
