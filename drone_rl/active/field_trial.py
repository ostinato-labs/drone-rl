"""Paired end-to-end evaluation. All planners fly with the same controller and resource model."""

import argparse
from pathlib import Path

import torch

from ..compare import write_csv
from .benchmark import KPI, mission, paired, summarize
from .controls import nearest
from .corridor import Corridor
from .env import ActiveEnv
from .learning import LAYOUTS, SEEDS
from .policy import act, load

ORDER = {"ppo": "PPO", "astar8": "A*", "dijkstra8": "Dijkstra", "theta": "Theta*"}
RULES = {"near_" + k: k for k in list(ORDER)[1:]}
CHECKS = ("grouped", "blind_grouped", "flat", "initial", "active_blind")
METHODS = (*ORDER, *RULES, *CHECKS)
OUTPUT = Path("runs/active/final")


def controller(name, train_seed, corridor, *, record=False, root=Path("runs/active")):
    if name not in METHODS:
        raise ValueError(name)
    planner = RULES.get(name, name)
    if planner not in list(ORDER)[1:]:
        planner = corridor
    verify = name not in RULES and name not in ("flat", "grouped", "blind_grouped")
    blind = name in ("active_blind", "blind_grouped")
    env = ActiveEnv(planner=planner, semantics=not blind, record=record, verify=verify)
    if name in RULES:
        return env, nearest
    family = "flat" if name == "flat" else ("verified" if verify else "grouped")
    variant = "active_blind" if blind else "active"
    stage = "initial" if name == "initial" else "best"
    actor = load(root / family / str(train_seed) / variant / (stage + ".pt"))
    if actor.variant != variant or actor.grouped != (family != "flat"):
        raise ValueError("Mismatched checkpoint")
    if actor.verify != verify:
        raise ValueError("Mismatched inspection protocol")
    return env, lambda obs: act(actor, obs)


def compare(out, layouts=LAYOUTS, seeds=SEEDS, methods=METHODS):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    corridor = Corridor()
    trials, stats = [], []
    for name in methods:
        rows = []
        for run in seeds:
            # A deterministic rule has exactly one run per layout. Replicate only
            # when pairing with the three trained actors, never count as more data.
            if name in RULES and rows:
                break
            env, decide = controller(name, run, corridor)
            with env:
                for seed in layouts:
                    result = mission(env, decide, seed)
                    rows.append(dict(method=name, train_seed=run if name not in RULES else "", **result))
        score = summarize(rows)
        print(name, *(f"{k}={score[k]}" for k in (*KPI, "collisions", "blocked")), flush=True)
        stats.append(dict(method=name, **score))
        trials.extend(rows)
        write_csv(out / "missions.csv", trials)
        write_csv(out / "metrics.csv", stats)
    grouped = [row for row in trials if row["method"] not in RULES]
    for row in trials:
        if row["method"] in RULES:
            grouped.extend(dict(row, train_seed=run) for run in seeds)
    if "ppo" in methods and len(methods) > 1:
        write_csv(out / "paired.csv", paired(grouped, treatment="ppo"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    compare(a.out, seeds=a.seeds, methods=a.methods)


if __name__ == "__main__":
    main()
