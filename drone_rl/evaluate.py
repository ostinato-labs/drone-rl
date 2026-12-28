"""Evaluate trained and rule-based policies on identical mock missions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import DOWN, N, RETURN, SKIP, DroneCleanupEnv
from .semantics import VOCAB
from .policy import Actor


POLICIES = ("nearest", "rule", "ppo")
# Target columns start with dx, dy, distance and availability. Only use observed fields.
WRAP = 4 + [(name, value) for name, choices in VOCAB.items()
            for value in choices].index(("wrap_sign", "visible"))


def load_policy(policy, checkpoint):
    if policy == "nearest":
        return None, True
    if policy == "rule":
        return cautious, True
    if policy != "ppo":
        raise ValueError(f"Unknown policy {policy}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = Actor()
    actor.load_state_dict(state["actor"])
    return actor.eval(), state["semantics"]


def nearest(obs):
    valid = np.flatnonzero(obs["mask"])
    choices = valid[valid < N]
    if len(choices):
        return int(choices[obs["targets"][choices, 2].argmin()])
    return DOWN if DOWN in valid else int(valid[0])


def cautious(obs):
    """Closest available target without visible entanglement, otherwise return or skip."""
    mask, targets = obs["mask"], obs["targets"]
    risky = targets[:, WRAP] > .5
    choices = np.flatnonzero(mask[:N] & ~risky)
    if len(choices):
        return int(choices[targets[choices, 2].argmin()])
    if mask[RETURN]:
        return RETURN
    if mask[SKIP] and np.any((targets[:, 2] == 0) & risky):
        return SKIP
    return nearest(obs)


@torch.no_grad()
def act(actor, obs):
    if actor is cautious:
        return cautious(obs)
    if actor is None:
        return nearest(obs)
    probs, _ = actor({k: v[None] for k, v in obs.items()})
    return int(probs.argmax(dim=-1).item())


def episode(env, actor, seed, render=None):
    obs, _ = env.reset(seed=seed)
    total = 0.
    while True:
        action = act(actor, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if render:
            render(env, info, total)
        if terminated or truncated:
            return {**info, "reward": total}


def evaluate(actor, semantics, seeds):
    env = DroneCleanupEnv(semantics=semantics)
    rows = [episode(env, actor, seed) for seed in seeds]
    keys = ("delivered", "attempts", "tangles", "collisions", "reward", "energy", "seconds")
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--replay", action="store_true", help="Watch one mission with pygame")
    parser.add_argument("--snapshot", type=Path, help="Save a replay frame as PNG without opening a window")
    parser.add_argument("--at", type=float, default=0., help="Replay time in simulated seconds")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    torch.set_num_threads(1)
    actor, semantics = load_policy("ppo", args.checkpoint)
    if args.replay or args.snapshot:
        from .replay import replay
        replay(DroneCleanupEnv(semantics=semantics), actor, args.seed, args.snapshot, args.at)
        return
    seeds = range(args.seed, args.seed + args.episodes)
    results = {"episodes": args.episodes, "semantics": semantics,
               "ppo": evaluate(actor, semantics, seeds),
               "nearest": evaluate(None, semantics, seeds)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
