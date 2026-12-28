"""Train an independent Tianshou route PPO on the existing six-field fixtures."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.policy import PPOPolicy

from .env import DroneCleanupEnv
from .planning import HOME
from .evaluate import episode, load_policy
from .objectives import PRIMARY, SCENARIOS, RewardWeights, metrics
from .route_mission import SHAPING, MissionWaypoints
from .waypoints import BUDGET_FEATURES, FEATURES, RISK_COST, RouteActor, RoutePolicy, WaypointEnv


class RouteCritic(nn.Module):
    def __init__(self, features=FEATURES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * features, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)
        )

    def forward(self, obs):
        x = torch.as_tensor(obs["edges"], dtype=torch.float32)
        valid = torch.as_tensor(obs["mask"], dtype=torch.bool).unsqueeze(-1)
        mean = (x * valid).sum(1) / valid.sum(1).clamp(min=1)
        return self.net(torch.cat((x[:, 0], mean), dim=-1))


def validate(planner, worlds):
    arrived, meters, risk, cost = [], [], [], []
    for env in worlds:
        for goal in env.points:
            r = planner.plan(env, HOME, goal)
            arrived.append(r.reached)
            meters.append(r.length)
            risk.append(r.risk)
            cost.append(r.length + RISK_COST * r.risk + 100 * (not r.reached))
    return dict(
        arrived=float(np.mean(arrived)),
        length=float(np.mean(meters)),
        risk=float(np.mean(risk)),
        cost=float(np.mean(cost)),
    )


def validate_mission(planner, task, weights):
    # Half at the primary budget. Use all eight settings for the other half.
    rows = []
    for i, budget in enumerate((PRIMARY,) * 16 + SCENARIOS * 2):
        env = DroneCleanupEnv(
            urban=True, planner="ppo", route_policy=planner, budget=budget, reward_weights=weights
        )
        rows.append(episode(env, task, 30000 + i))
    counts = {
        k: sum(row[k] for row in rows)
        for k in ("delivered", "energy", "tangles", "attempts", "arrivals", "legs")
    }
    return dict(reward=float(np.mean([r["reward"] for r in rows])), **metrics(**counts, episodes=len(rows)))


def budget_actor(checkpoint):
    # Both arms start from the same urban actor. The new input columns have
    # zero weights initially and receive gradients during PPO training.
    original = RoutePolicy.load(checkpoint)
    if original.budgeted:
        raise ValueError("Use a v1 waypoint checkpoint for warm-starting")
    weights = original.actor.state_dict()
    weights["score.0.weight"] = torch.nn.functional.pad(
        weights["score.0.weight"], (0, BUDGET_FEATURES - FEATURES)
    )
    actor = RouteActor(BUDGET_FEATURES)
    actor.load_state_dict(weights)
    return actor


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    urban = getattr(args, "scene", "lab") == "urban"
    budgeted = getattr(args, "budgeted", False)
    if budgeted:
        if not urban:
            raise ValueError("Budgeted waypoint training requires the urban scene")
        task, uses_fields = load_policy("ppo", args.task_checkpoint)
        if not uses_fields:
            raise ValueError("Expected a frozen six-field task controller")
        task.requires_grad_(False)
        weights = RewardWeights()
        actor, critic = budget_actor(args.warm_start), RouteCritic(BUDGET_FEATURES)

        def make_env():
            return MissionWaypoints(task, args.semantics, weights=weights)
    else:
        worlds = []
        for seed in range(10000, 10010):
            world = DroneCleanupEnv(urban=urban)
            world.reset(seed=seed)
            worlds.append(world)
        actor, critic = RouteActor(), RouteCritic()

        def make_env():
            return WaypointEnv(args.semantics, urban=urban)

    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=args.lr)
    policy = PPOPolicy(
        actor,
        critic,
        optimizer,
        torch.distributions.Categorical,
        action_space=make_env().action_space,
        action_scaling=False,
        deterministic_eval=True,
        discount_factor=0.99,
        gae_lambda=0.95,
        eps_clip=0.2,
        max_grad_norm=0.5,
        ent_coef=0.005,
        reward_normalization=budgeted,
    )
    planner = RoutePolicy(actor, args.semantics, budgeted=budgeted)
    envs = DummyVectorEnv([make_env] * args.envs)
    try:
        envs.seed(args.seed)
        buffer = VectorReplayBuffer(args.steps, args.envs)
        collector = Collector(policy, envs, buffer)
        best = np.inf
        with (args.out / "metrics.csv").open("w", newline="") as f:
            for i in range(args.updates + 1):
                if i:
                    policy.train()
                    collector.collect(n_step=args.steps)
                    losses = policy.update(0, buffer, batch_size=args.batch, repeat=4)
                    collector.reset_buffer(keep_statistics=True)
                    loss = float(np.mean(losses["loss"]))
                    if not np.isfinite(loss):
                        raise RuntimeError("Non-finite training loss")
                if budgeted and i % 4 and i != args.updates:
                    continue
                policy.eval()
                stats = validate_mission(planner, task, weights) if budgeted else validate(planner, worlds)
                row = dict(update=i, steps=i * args.steps, loss=loss if i else None, **stats)
                if not i:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                summary = " ".join(f"{key}={value:.4f}" for key, value in stats.items() if value is not None)
                print(f"{i}/{args.updates} val {summary}", flush=True)
                state = dict(
                    model="waypoints-budget-v2" if budgeted else "waypoints-v1",
                    scene="urban" if urban else "lab",
                    actor=actor.state_dict(),
                    semantics=args.semantics,
                    seed=args.seed,
                    steps=row["steps"],
                    validation=stats,
                )
                if budgeted:
                    state.update(
                        task_checkpoint=str(args.task_checkpoint),
                        warm_start=str(args.warm_start),
                        budgets=[asdict(b) for b in SCENARIOS],
                        weights=asdict(weights),
                        shaping=SHAPING,
                        lr=args.lr,
                        envs=args.envs,
                        batch=args.batch,
                    )
                cost = -stats["reward"] if budgeted else stats["cost"]
                if i and cost < best:
                    torch.save(state, args.out / "best.pt")
                    best = cost
                if i == args.updates:
                    torch.save(state, args.out / "last.pt")
    finally:
        envs.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=("lab", "urban"), default="lab")
    p.add_argument("--budgeted", action="store_true", help="Train on complete urban cleanup missions")
    p.add_argument("--task-checkpoint", type=Path, default=Path("runs/budget/semantic/best.pt"))
    p.add_argument("--warm-start", type=Path, default=Path("runs/urban/route-ppo/best.pt"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--updates", type=int, default=48)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--no-semantics", dest="semantics", action="store_false")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (
        min(args.updates, args.envs) < 1
        or min(args.steps, args.batch) < 2
        or args.steps % args.envs
        or args.lr <= 0
    ):
        p.error("Use positive settings, at least two steps and batch size, and steps divisible by envs")
    if args.budgeted and args.scene != "urban":
        p.error("Use --scene urban with --budgeted")
    if args.budgeted and not args.out:
        args.out = Path("runs/budget") / ("route-ppo" if args.semantics else "route-blind")
    if not args.out:
        args.out = Path("runs/route-ppo" if args.semantics else "runs/route-geometry")
        if args.scene == "urban":
            args.out = Path("runs/urban") / args.out.name
    train(args)


if __name__ == "__main__":
    main()
