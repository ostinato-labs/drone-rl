"""Train a masked discrete Tianshou PPO policy on the mock river missions."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv

from .env import DroneCleanupEnv
from .evaluate import evaluate, episode
from .objectives import Budget, RewardWeights, SCENARIOS, PRIMARY, metrics
from .policy import make_policy


def validate_budgets(actor, make_env, pool):
    # Every update is scored on the same disjoint layouts and limits.
    results = [episode(make_env(b), actor, 10000 + i) for i, b in enumerate(pool * 4)]
    counts = {
        k: sum(r[k] for r in results)
        for k in ("delivered", "energy", "tangles", "attempts", "arrivals", "legs")
    }
    scores = metrics(**counts, episodes=len(results))
    return dict(reward=float(np.mean([r["reward"] for r in results])), **scores)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    budgeted = getattr(args, "budgeted", False)
    pool = getattr(args, "pool", SCENARIOS)
    weights = getattr(args, "weights", RewardWeights())

    def make_env(fixed=None):
        if not budgeted:
            return DroneCleanupEnv(semantics=args.semantics)
        return DroneCleanupEnv(
            semantics=args.semantics,
            planner="theta",
            urban=True,
            budget=fixed or Budget(),
            reward_weights=weights,
            budget_pool=() if fixed else pool,
        )

    policy = make_policy(make_env().action_space)
    envs = DummyVectorEnv([make_env] * args.envs)
    try:
        envs.seed(args.seed)
        buffer = VectorReplayBuffer(args.steps, args.envs)
        collector = Collector(policy, envs, buffer)
        best = -np.inf
        with (args.out / "metrics.csv").open("w", newline="") as f:
            for update in range(1, args.updates + 1):
                policy.train()
                collector.collect(n_step=args.steps)
                losses = policy.update(0, buffer, batch_size=args.batch, repeat=4)
                collector.reset_buffer(keep_statistics=True)
                loss = float(np.mean(losses["loss"]))
                if not np.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at update {update}")

                if budgeted and update % 4 and update != args.updates:
                    continue
                policy.eval()
                validation = (
                    validate_budgets(policy.actor, make_env, pool)
                    if budgeted
                    else evaluate(policy.actor, args.semantics, range(10000, 10010))
                )
                row = dict(update=update, steps=update * args.steps, loss=loss, **validation)
                if f.tell() == 0:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                delivered = row["delivered_per_mission" if budgeted else "delivered"]
                print(
                    f"[{update}/{args.updates}] steps={row['steps']} loss={loss:.3f} "
                    f"val_return={row['reward']:.2f} delivered={delivered:.2f}",
                    flush=True,
                )
                snapshot = {
                    "actor": policy.actor.state_dict(),
                    "semantics": args.semantics,
                    "steps": row["steps"],
                    "seed": args.seed,
                }
                if budgeted:
                    snapshot["budgeted"] = dict(
                        scene="urban",
                        planner="theta",
                        weights=asdict(weights),
                        pool=[asdict(b) for b in pool],
                        validation=validation,
                    )
                if row["reward"] > best:
                    best = row["reward"]
                    torch.save(snapshot, args.out / "best.pt")
                if update == args.updates:
                    torch.save(snapshot, args.out / "last.pt")
    finally:
        envs.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1024, help="Total transitions per PPO update")
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--budgeted", action="store_true", help="Train urban task PPO under hard time and energy limits"
    )
    parser.add_argument("--time-limit", type=float, help="Use a single deadline in seconds with --budgeted")
    parser.add_argument("--energy-limit", type=float, help="Use a single charge limit with --budgeted")
    for key, default in asdict(RewardWeights()).items():
        parser.add_argument(f"--w-{key}", type=float, default=default)
    parser.add_argument("--no-semantics", dest="semantics", action="store_false")
    args = parser.parse_args()
    if args.updates < 1 or args.envs < 1 or args.steps < 2 or args.batch < 2:
        parser.error("Use positive updates/envs and at least two steps and batch size")
    if args.steps % args.envs:
        parser.error("--steps must be divisible by --envs")
    try:
        args.weights = RewardWeights(**{key: getattr(args, "w_" + key) for key in asdict(RewardWeights())})
        if args.time_limit is not None or args.energy_limit is not None:
            args.pool = (
                Budget(
                    PRIMARY.seconds if args.time_limit is None else args.time_limit,
                    PRIMARY.energy if args.energy_limit is None else args.energy_limit,
                ),
            )
        if not args.budgeted and (hasattr(args, "pool") or args.weights != RewardWeights()):
            parser.error("Use --budgeted with custom limits or weights")
    except ValueError as exc:
        parser.error(str(exc))
    if args.out is None:
        if args.budgeted:
            args.out = Path("runs/budget") / ("semantic" if args.semantics else "blind")
        else:
            args.out = Path("runs/crowdnav" if args.semantics else "runs/crowdnav-geometry")
    train(args)


if __name__ == "__main__":
    main()
