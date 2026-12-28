"""Matched initialization, retraining and feature controls for the single-drone task PPO."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..compare import write_csv
from ..semantics import MOCKS, VOCAB
from . import schema as s
from .benchmark import mission, paired, summarize
from .env import ActiveEnv, EDGE, EDGE_WIDTH, view_fields
from .policy import Actor, VARIANTS, act, load
from .train import validate

# The legacy root contains the original seed 42 and two replicas. No run is overwritten.
ROOT = Path("runs/active")
SEEDS = (42, 43, 44)
LAYOUTS = range(40000, 40100)
CORE = ("prior_init", "prior_best", "initial", "active", "last", "uniform_best", "uniform_last")
METHODS = (*CORE, "uniform", "prior_only", "active_blind", "passive", "blind", "hidden", "no_inspect")
LABELS = dict(
    prior_init="旧版 · 未训练",
    prior_best="旧版 · 训练后",
    initial="随机打分 · 未训练",
    active="随机打分 · 训练后",
    last="随机打分 · 末轮",
    uniform="等概率 · 未训练",
    uniform_best="等概率 · 训练后",
    uniform_last="等概率 · 末轮",
    prior_only="仅手工打分",
    active_blind="无语义 · 可复查",
    passive="六字段 · 禁复查",
    blind="无语义 · 禁复查",
    hidden="训练后屏蔽六字段",
    no_inspect="训练后禁复查",
)


def legacy_folder(root, seed):
    return (root if seed == SEEDS[0] else root / "replicas" / str(seed)) / "active"


def check_pair(old, new, uniform, seed):
    """Recover the exact old initialization and check its original validation log."""
    torch.manual_seed(seed)
    prior = Actor(action_prior=True).eval()
    initial = load(new / "active/initial.pt")
    if initial.skip.weight.any():
        raise ValueError("Expected a zero-initialized residual")
    for name, value in prior.state_dict().items():
        if name != "skip.weight" and not torch.equal(value, initial.state_dict()[name]):
            raise ValueError(f"Unmatched random initialization for {name}")
    with (old / "metrics.csv").open() as file:
        row = next(csv.DictReader(file))
    with ActiveEnv() as env:
        scores = validate(prior, env)
    if int(row["steps"]) != 0 or any(not np.isclose(float(row[k]), v) for k, v in scores.items()):
        raise ValueError("Legacy initialization does not reproduce validation")
    baseline = torch.load(old / "last.pt", weights_only=True, map_location="cpu")
    for path in [*(new / v for v in VARIANTS), uniform]:
        variant = path.name
        run = torch.load(path / "last.pt", weights_only=True, map_location="cpu")
        if run.get("uniform_init", False) != (path == uniform):
            raise ValueError(f"Unexpected initialization for {path}")
        for k in ("model", "seed", "update", "steps", "batch", "envs", "lr", "planner", "budget"):
            if run[k] != baseline[k]:
                raise ValueError(f"Unmatched {k} for {variant}")
        if run["action_prior"] or run["seed"] != seed or run["variant"] != variant:
            raise ValueError(f"Unexpected checkpoint for {variant}")
    return prior, initial


def rotate_edge(obs, start, turns):
    """Change the four views' exposed_edge and its derived feature together."""
    x = obs["options"].copy()
    rows = x[start : start + 4]
    for col in (s.OPEN, slice(s.SEM + EDGE, s.SEM + EDGE + EDGE_WIDTH)):
        rows[:, col] = np.roll(rows[:, col], turns, axis=0)
    return dict(obs, options=x)


def probes(layouts):
    """Inspect each initially visible item separately, before any controller acts."""
    with ActiveEnv() as env:
        for seed in layouts:
            initial, _ = env.reset(seed=seed)
            for target in np.flatnonzero(initial["mask"][s.LOOK : s.PICK]):
                env.reset(seed=seed)
                obs = env.step(s.LOOK + int(target))[0]
                start = s.PICK + 4 * int(target)
                group = slice(start, start + 4)
                if obs["mask"][group].all() and (obs["options"][group, s.OPEN] == 1).sum() == 1:
                    for turns in range(4):
                        yield start, rotate_edge(obs, start, turns)


def stack(observations):
    return {k: np.stack([obs[k] for obs in observations]) for k in observations[0]}


@torch.inference_mode()
def direction_test(actor, cases):
    """Rank only the inspected target's four directions, keeping the full context."""
    starts, states = zip(*cases)
    choices = np.asarray(starts)[:, None] + np.arange(4)
    batch = stack(states)
    ids = np.arange(len(cases))[:, None]
    truth = batch["options"][ids, choices, s.OPEN].argmax(1)
    scores = actor(batch)[0].numpy()[ids, choices]
    return dict(matches=int((scores.argmax(1) == truth).sum()), cases=len(cases))


def same_category(obs, start, clear):
    """Swap two existing mock profiles in the inspected slot, holding category and geometry fixed."""
    x = obs["options"].copy()
    rows = x[start : start + 4]
    names = VOCAB["category"]
    category = names[rows[0, s.SEM : s.SEM + len(names)].argmax()]
    (profile,) = [
        m for m in MOCKS if m.fields["category"] == category and (m.fields["visibility"] == "clear") == clear
    ]
    exposed = rows[:, s.OPEN].argmax()
    for side, row in enumerate(rows):
        row[s.SEM :] = view_fields(profile, True, side, exposed)
        row[s.OPEN] = row[s.SEM + EDGE] - row[s.SEM + EDGE + 1]
    return dict(obs, options=x)


@torch.inference_mode()
def profile_test(actor, cases):
    """Let the actor choose freely between all options after a same-category substitution."""
    starts = np.asarray([k for k, _ in cases])
    choices = []
    for clear in (True, False):
        batch = stack([same_category(obs, k, clear) for k, obs in cases])
        actions = actor(batch)[0].argmax(-1).numpy()
        choices.append((actions >= starts) & (actions < starts + 4))
    clear, other = choices
    return dict(
        clear_chosen=int(clear.sum()),
        other_chosen=int(other.sum()),
        clear_only=int((clear & ~other).sum()),
        other_only=int((other & ~clear).sum()),
    )


@torch.inference_mode()
def sensitivity(actor, states):
    """One-step removal on exactly the states visited by the intact model."""
    batch = stack(states)
    options = batch["options"]
    baseline = actor(batch)[0].argmax(-1)
    col = s.SEM
    for field, values in VOCAB.items():
        x = options.copy()
        x[:, :, col : col + len(values)] = 0
        if field == "exposed_edge":
            x[:, :, s.OPEN] = 0
        col += len(values)
        visible = np.any(x != options, axis=(1, 2))
        masked = actor(dict(batch, options=x))[0].argmax(-1)
        changes = (masked != baseline).numpy()
        yield dict(field=field, decisions=len(states), visible=int(visible.sum()), changed=int(changes.sum()))


def collect(method, actor, seed, layouts):
    variant = {"hidden": "active_blind", "no_inspect": "passive"}.get(method, method)
    semantics, active = VARIANTS.get(variant, VARIANTS["active"])
    traces, trials = [], []
    with ActiveEnv(semantics=semantics, active=active) as env:
        for layout in layouts:
            if method == "uniform":
                actor.tie_rng = np.random.default_rng([seed, layout])
            counts = dict(recoveries=0, reviewed=0, edge_available=0, edge_chosen=0)

            def decide(obs):
                if method == "active" and obs["mask"].sum() > 1:
                    traces.append(obs)
                action = act(actor, obs)
                kind, target, _ = s.decode(action)
                if kind == "recover":
                    counts["recoveries"] += 1
                    x = obs["options"]
                    counts["reviewed"] += int(x[action, s.CLOSE])
                    start = s.PICK + 4 * target
                    counts["edge_available"] += int(np.any(x[start : start + 4, s.OPEN] == 1))
                    counts["edge_chosen"] += int(x[action, s.OPEN] == 1)
                return action

            trial = mission(env, decide, layout)
            first = s.decode(json.loads(trial["actions"])[0][0])[0]
            trials.append(dict(method=method, train_seed=seed, **trial, **counts, first=first))
    return trials, traces


def evaluate(seed):
    torch.set_num_threads(1)
    old, new = legacy_folder(ROOT, seed), ROOT / "neutral" / str(seed)
    uniform = ROOT / "uniform" / str(seed) / "active"
    prior, initial = check_pair(old, new, uniform, seed)
    trained = load(new / "active/best.pt")
    actors = dict(
        prior_init=prior,
        initial=initial,
        prior_best=load(old / "best.pt"),
        active=trained,
        last=load(new / "active/last.pt"),
        hidden=trained,
        no_inspect=trained,
        uniform=load(uniform / "initial.pt"),
        uniform_best=load(uniform / "best.pt"),
        uniform_last=load(uniform / "last.pt"),
        prior_only=Actor(action_prior=True).eval(),
    )
    # Isolate the original linear rule from the random network.
    with torch.no_grad():
        for param in actors["prior_only"].score.parameters():
            param.zero_()
    for variant in ("active_blind", "blind", "passive"):
        actors[variant] = load(new / variant / "best.pt")
    cases = list(probes(LAYOUTS))
    rows, rotations, ablations = [], [], []
    for method in METHODS:
        actor = actors[method]
        trials, states = collect(method, actor, seed, LAYOUTS)
        rows.extend(trials)
        if method in CORE:
            rotations.append(
                dict(
                    method=method,
                    train_seed=seed,
                    **direction_test(actor, cases),
                    **profile_test(actor, cases),
                )
            )
        if method == "active":
            ablations.extend(dict(train_seed=seed, **r) for r in sensitivity(actor, states))
        print(f"{seed} {method} {summarize(trials)['delivered_per_mission']:.2f}", flush=True)
    return rows, rotations, ablations


def aggregate(rows):
    n = len(rows)
    return dict(
        **summarize(rows),
        **{k: sum(r[k] for r in rows) for k in ("recoveries", "reviewed", "edge_available", "edge_chosen")},
        **{
            f"first_{k}": sum(r["first"] == k for r in rows)
            for k in ("inspect", "return", "recover", "scout")
        },
        empty_pct=100 * sum(r["attempts"] == 0 for r in rows) / n,
        attempts_per_mission=sum(r["attempts"] for r in rows) / n,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 4), default=3)
    args = p.parse_args()
    out = ROOT / "neutral/comparison"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate, SEEDS))
    rows, rotations, ablations = ([r for result in results for r in result[i]] for i in range(3))
    summary, replicas = [], []
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        summary.append(dict(method=method, **aggregate(subset)))
        for seed in SEEDS:
            repeats = [r for r in subset if r["train_seed"] == seed]
            replicas.append(dict(method=method, train_seed=seed, **aggregate(repeats)))
    deltas = []
    for treatment, controls in (
        ("active", METHODS),
        ("uniform_best", ("uniform", "prior_init", "prior_best", "active_blind", "passive")),
        ("prior_best", ("prior_init",)),
        ("prior_init", ("prior_only", "initial")),
        ("passive", ("blind",)),
    ):
        subset = [r for r in rows if r["method"] == treatment or r["method"] in controls]
        deltas.extend(dict(treatment=treatment, **r) for r in paired(subset, treatment=treatment))
    for name, data in (
        ("episodes", rows),
        ("summary", summary),
        ("replicas", replicas),
        ("paired", deltas),
        ("directions", rotations),
        ("fields", ablations),
    ):
        write_csv(out / f"{name}.csv", data)


if __name__ == "__main__":
    main()
