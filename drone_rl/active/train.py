"""Train a masked task PPO with Tianshou on urban missions using the existing six-field fixtures."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv

from ..objectives import PRIMARY, metrics
from .env import ActiveEnv
from .policy import MODEL, VARIANTS, act, make_policy

VALIDATION = range(31000, 31016)


def validate(actor, env, seeds=VALIDATION):
    totals = {k: 0 for k in ("delivered", "energy", "tangles", "attempts", "arrivals", "legs")}
    reward_sum = scans = surveys = 0
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        while True:
            obs, reward, term, trunc, info = env.step(act(actor, obs))
            reward_sum += reward
            if term or trunc:
                break
        for key in totals:
            totals[key] += info[key]
        scans += info["scans"]
        surveys += info["surveys"]
    n = len(seeds)
    return dict(reward=reward_sum / n, **metrics(**totals, episodes=n), scans=scans / n, surveys=surveys / n)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    semantics, active = VARIANTS[args.variant]

    verify = getattr(args, "verify", False)

    def make_env():
        return ActiveEnv(semantics=semantics, active=active, planner="theta", budget=PRIMARY, verify=verify)

    prior = getattr(args, "action_prior", False)
    uniform_init = getattr(args, "uniform_init", False)
    root = Path("runs/active")
    grouped = getattr(args, "grouped", False)
    family = "grouped" if grouped else ("uniform" if uniform_init else "neutral")
    if verify:
        family = "verified"
    out = args.out or (root if prior else root / family / str(args.seed)) / args.variant
    out.mkdir(parents=True, exist_ok=True)
    validation = make_env()
    policy = make_policy(validation.action_space, args.lr, action_prior=prior, grouped=grouped)
    if uniform_init or grouped:
        policy.actor.uniform_start(args.seed)
    envs = DummyVectorEnv([make_env] * args.envs)
    try:
        # Vector environments use separate reproducible RNG streams.
        envs.seed(1_000_000 + args.seed)
        buffer = VectorReplayBuffer(args.steps, args.envs)
        collector = Collector(policy, envs, buffer)
        best = -np.inf
        with (out / "metrics.csv").open("w", newline="") as f:
            writer = None
            for update in range(args.updates + 1):
                loss = None
                if update:
                    if update == 1 and (uniform_init or grouped):
                        policy.actor.tie_rng = None
                    policy.train()
                    collector.collect(n_step=args.steps)
                    losses = policy.update(0, buffer, batch_size=args.batch, repeat=4)
                    collector.reset_buffer(keep_statistics=True)
                    loss = float(np.mean(losses["loss"]))
                    if not np.isfinite(loss):
                        raise RuntimeError(f"Non-finite training loss at update {update}")
                if update % 4 and update != args.updates:
                    continue
                policy.eval()
                scores = validate(policy.actor, validation)
                row = dict(update=update, steps=update * args.steps, loss=loss, **scores)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(
                    f"{args.variant} [{update}/{args.updates}] "
                    + " ".join(f"{k}={v:.3f}" for k, v in scores.items() if v is not None),
                    flush=True,
                )
                state = dict(
                    model=MODEL,
                    action_prior=prior,
                    grouped=grouped,
                    verify=verify,
                    uniform_init=uniform_init,
                    variant=args.variant,
                    actor=policy.actor.state_dict(),
                    seed=args.seed,
                    envs=args.envs,
                    steps=row["steps"],
                    update=update,
                    batch=args.batch,
                    lr=args.lr,
                    planner="theta",
                    budget=asdict(PRIMARY),
                    semantics=semantics,
                    active=active,
                    validation=scores,
                )
                if update == 0:
                    torch.save(state, out / "initial.pt")
                    continue
                if scores["reward"] > best:
                    torch.save(state, out / "best.pt")
                    best = scores["reward"]
                if update == args.updates:
                    torch.save(state, out / "last.pt")
    finally:
        envs.close()
        validation.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, default="active")
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--verify", action="store_true", help="Require a feasible inspection attempt before pickup"
    )
    init = p.add_mutually_exclusive_group()
    init.add_argument(
        "--grouped", action="store_true", help="Train a pickup intent with conditional approach side"
    )
    init.add_argument(
        "--uniform-init", action="store_true", help="Start all legal actions at equal probability"
    )
    init.add_argument(
        "--action-prior", action="store_true", help="Reproduce the legacy hand-biased initialization"
    )
    args = p.parse_args()
    if args.verify and (not args.grouped or not VARIANTS[args.variant][1]):
        p.error("--verify requires --grouped and an active sensing variant")
    if (
        min(args.updates, args.envs) < 1
        or min(args.steps, args.batch) < 2
        or args.steps % args.envs
        or args.seed < 0
        or not 0 < args.lr < float("inf")
    ):
        p.error(
            "Use positive updates, envs, lr, at least two steps and batch size, steps divisible by envs and seed >= 0"
        )
    train(args)


if __name__ == "__main__":
    main()
