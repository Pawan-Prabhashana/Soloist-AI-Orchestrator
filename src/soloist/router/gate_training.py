"""Builds the gate's training table from benchmark runs and tests it out of fold."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from soloist.bench.analysis import bootstrap, index_runs, replay_tries, run_cost
from soloist.router import policy
from soloist.router.features import (
    QUESTION_FEATURES,
    SIGNAL_FEATURES,
    question_features,
    signal_features,
)
from soloist.router.gate import STAY, Gate
from soloist.stopping import lead_of
from soloist.types import Task


@dataclass(frozen=True)
class GateTable:
    """Rows are questions. Columns are moves, with staying solo first.

    `extra` is what a move adds after the first attempt. `total` includes that attempt.
    `fixed` maps every setup to its accuracy and cost when it is always used on its own.
    """

    tasks: list[str]
    families: np.ndarray
    groups: np.ndarray
    x: np.ndarray
    moves: tuple[str, ...]
    correct: np.ndarray
    extra: np.ndarray
    total: np.ndarray
    fixed_correct: dict[str, np.ndarray]
    fixed_cost: dict[str, np.ndarray]


def group_of(task_id: str) -> str:
    """A bundle and its chain hold the same questions, so they must share a fold."""
    family, _, rest = task_id.partition("-")
    return f"pair-{rest}" if family in {"bundle", "chain"} else task_id


def build_table(
    runs: Sequence[dict[str, Any]],
    tasks: dict[str, Task],
    models: Sequence[str],
    tries: int = 3,
    lead: int = 2,
) -> GateTable:
    """`models` runs from smallest to largest. The first attempt is always models[0] solo.

    A setup becomes a move only when it was run on every question, so all moves are compared
    on the same ground.
    """
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for run in runs:
        table.setdefault((run["task"], run["model"]), {})[run["setup"]] = run
    names = sorted(
        {t for t, _ in table if all("solo" in table.get((t, m), {}) for m in models)}
        & {t for t, m in index_runs(runs) if m == models[0]}
    )
    offered = {m: set.intersection(*(set(table[name, m]) for name in names)) for m in models}
    stop = lead_of(lead)
    fixed_correct: dict[str, list[float]] = {}
    fixed_cost: dict[str, list[float]] = {}
    x = []
    for name in names:
        first = table[name, models[0]]["solo"]
        x.append(
            np.concatenate([question_features(tasks[name]), signal_features(first["signals"])])
        )
        for model in models:
            for setup in sorted(offered[model]):
                run = table[name, model][setup]
                if setup == "tries":
                    again = replay_tries(run, limit=tries, stop=stop)
                    right, cost = again.correct, again.cost
                else:
                    right, cost = run["correct"], run_cost(run)
                fixed_correct.setdefault(f"{model}/{setup}", []).append(right)
                fixed_cost.setdefault(f"{model}/{setup}", []).append(cost)

    correct = {k: np.array(v) for k, v in fixed_correct.items()}
    cost = {k: np.array(v) for k, v in fixed_cost.items()}
    start = f"{models[0]}/solo"
    moves = (STAY, *[k for k in correct if k != start])
    shared = {f"{models[0]}/tries", f"{models[0]}/critic"}
    zero = np.zeros(len(names))
    extra = np.stack(
        [
            zero if m == STAY else np.maximum(cost[m] - (cost[start] if m in shared else 0), 0)
            for m in moves
        ],
        1,
    )
    return GateTable(
        tasks=names,
        families=np.array([tasks[n].family for n in names]),
        groups=np.array([group_of(n) for n in names]),
        x=np.array(x),
        moves=moves,
        correct=np.stack([correct[start if m == STAY else m] for m in moves], 1),
        extra=extra,
        total=extra + cost[start][:, None],
        fixed_correct=correct,
        fixed_cost=cost,
    )


def columns(drop: Sequence[str] = ()) -> np.ndarray:
    names = (*QUESTION_FEATURES, *SIGNAL_FEATURES)
    return np.array([i for i, n in enumerate(names) if n not in drop])


def out_of_fold(
    table: GateTable,
    folds: int = 10,
    repeats: int = 5,
    strength: float = 0.1,
    keep: np.ndarray | None = None,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predictions for every question from gates that never saw it or its twin."""
    x = table.x if keep is None else table.x[:, keep]
    unique = np.unique(table.groups)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(repeats):
        fold_of = dict(zip(rng.permutation(unique), np.arange(len(unique)) % folds))
        fold = np.array([fold_of[g] for g in table.groups])
        chance = np.zeros_like(table.correct)
        extra = np.zeros_like(table.extra)
        for f in range(folds):
            seen, held = fold != f, fold == f
            gate = Gate.fit(x[seen], table.correct[seen], table.extra[seen], table.moves, strength)
            chance[held], extra[held] = gate.predict(x[held])
        out.append((chance, extra))
    return out


def fixed_results(table: GateTable) -> dict[str, policy.Result]:
    return {
        k: policy.Result(float(table.fixed_correct[k].mean()), float(v.mean()), np.empty(0))
        for k, v in table.fixed_cost.items()
    }


def evaluate_gate(
    table: GateTable,
    predictions: list[tuple[np.ndarray, np.ndarray]],
    budgets: Sequence[float],
    margin: float = 0.0,
) -> list[dict[str, Any]]:
    """Accuracy at each average budget, against randomly mixing fixed setups at the same cost.

    The price is set from predicted costs alone, so no held-out answer is used to tune it.
    """
    rows = np.arange(len(table.tasks))
    fixed = list(fixed_results(table).values())
    start_cost = float(table.total[:, 0].mean())
    report = []
    for budget in budgets:
        if budget < start_cost:
            continue
        right, spent, picks_all = [], [], []
        for chance, extra in predictions:
            price = policy.price_for_budget(chance, extra, budget - start_cost)
            picks = policy.solo_first(chance, extra, price, margin)
            right.append(table.correct[rows, picks])
            spent.append(table.total[rows, picks])
            picks_all.append(picks)
        right_mean, spent_mean = np.mean(right, 0), np.mean(spent, 0)
        accuracy, low, high = bootstrap(right_mean, table.groups, draws=2000)
        share = np.bincount(np.concatenate(picks_all), minlength=len(table.moves))
        report.append(
            {
                "budget": float(budget),
                "accuracy": accuracy,
                "low": low,
                "high": high,
                "cost": float(spent_mean.mean()),
                "mixing_line": policy.mixing_line(fixed, float(spent_mean.mean())),
                "share": dict(zip(table.moves, (share / share.sum()).round(4).tolist())),
            }
        )
    return report
