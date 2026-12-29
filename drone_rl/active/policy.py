"""Masked, permutation-equivariant Tianshou actor over the public mission options."""

from math import log

import numpy as np
import torch
from torch import nn
from tianshou.policy import PPOPolicy

from . import schema as s

VARIANTS = {
    "blind": (False, False),
    "passive": (True, False),
    "active": (True, True),
    "active_blind": (False, True),
}
MODEL = "active-mission-v1"
WIDTH = 48


def _features(obs):
    x = torch.as_tensor(obs["options"], dtype=torch.float32)
    state = torch.as_tensor(obs["state"], dtype=torch.float32)
    mask = torch.as_tensor(obs["mask"], dtype=torch.bool)
    return x, state, mask


def _pool(h, mask):
    # Both statistics ignore illegal rows, including targets never detected.
    valid = mask.unsqueeze(-1)
    mean = h.masked_fill(~valid, 0).sum(-2) / valid.sum(-2).clamp_min(1)
    peak = h.masked_fill(~valid, -torch.inf).amax(-2)
    return torch.cat((mean, peak), dim=-1)


class Actor(nn.Module):
    def __init__(self, *, action_prior=False, grouped=False):
        super().__init__()
        self.grouped = grouped
        self.encode = nn.Sequential(nn.Linear(s.FEATURES, WIDTH), nn.Tanh())
        self.context = nn.Linear(2 * WIDTH + s.STATE, WIDTH)
        self.score = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1))
        # Keep both the RNG stream and the trainable architecture identical.
        # Only the legacy experiment starts with hand-written action scores.
        self.skip = nn.Linear(s.FEATURES, 1, bias=False)
        nn.init.zeros_(self.skip.weight)
        if action_prior:
            self._legacy_prior()

    def uniform_start(self, seed):
        # No dependence on action index when all logits tie at update 0.
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        nn.init.zeros_(self.skip.weight)
        self.tie_rng = np.random.default_rng(seed)

    @torch.no_grad()
    def _legacy_prior(self):
        w = self.skip.weight[0]
        w[s.SCOUT], w[s.INSPECT], w[s.RECOVER], w[s.RETURN] = -1.4, 0.4, 1.1 - log(4), -2.0
        w[s.DIST], w[s.BACK_E], w[s.OPEN] = -2.0, -1.0, 2.0

    def forward(self, obs, state=None, info=None):
        x, global_state, mask = _features(obs)
        local = self.encode(x)
        context = self.context(torch.cat((_pool(local, mask), global_state), -1))
        logits = (self.score(local + context.unsqueeze(-2)) + self.skip(x)).squeeze(-1)
        if self.grouped:
            # A pickup is one intent with a conditional distribution over legal sides.
            # This keeps duplicating an identical direction from changing its prior mass.
            count = mask[..., s.PICK : s.END].unflatten(-1, (s.N, 4)).sum(-1).clamp_min(1)
            correction = torch.zeros_like(logits)
            correction[..., s.PICK : s.END] = count.log().repeat_interleave(4, dim=-1)
            logits = logits - correction
        return logits.masked_fill(~mask, -torch.inf).softmax(-1), state


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(s.FEATURES, WIDTH), nn.Tanh())
        self.value = nn.Sequential(nn.Linear(2 * WIDTH + s.STATE, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, obs):
        x, global_state, mask = _features(obs)
        return self.value(torch.cat((_pool(self.encode(x), mask), global_state), dim=-1))


def make_policy(action_space, lr=0.001, *, action_prior=False, grouped=False):
    actor, critic = Actor(action_prior=action_prior, grouped=grouped), Critic()
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=lr)
    return PPOPolicy(
        actor,
        critic,
        optimizer,
        torch.distributions.Categorical,
        action_space=action_space,
        action_scaling=False,
        deterministic_eval=True,
        discount_factor=0.99,
        gae_lambda=0.95,
        eps_clip=0.2,
        max_grad_norm=0.5,
        ent_coef=0.01,
        reward_normalization=True,
    )


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("model") != MODEL or data.get("variant") not in VARIANTS:
        raise ValueError("Expected an active mission PPO checkpoint")
    actor = Actor(grouped=data.get("grouped", False))
    actor.load_state_dict(data["actor"])
    actor.variant = data["variant"]
    actor.verify = data.get("verify", False)
    if (data.get("uniform_init") or data.get("grouped")) and data["update"] == 0:
        actor.tie_rng = np.random.default_rng(data["seed"])
    return actor.eval()


@torch.inference_mode()
def act(actor, obs):
    probs = actor(obs)[0]
    if getattr(actor, "tie_rng", None) is not None:
        if getattr(actor, "grouped", False):
            return int(actor.tie_rng.choice(len(probs), p=probs.numpy()))
        return int(actor.tie_rng.choice(np.flatnonzero(probs.numpy() == probs.max().item())))
    if getattr(actor, "grouped", False):
        sides = probs[s.PICK : s.END].reshape(s.N, 4)
        intent = int(torch.cat((probs[: s.PICK], sides.sum(-1), probs[s.END :])).argmax())
        if intent == s.PICK + s.N:
            return s.END
        if intent >= s.PICK:
            i = intent - s.PICK
            return s.PICK + i * 4 + int(sides[i].argmax())
        return intent
    return int(probs.argmax(-1).item())
