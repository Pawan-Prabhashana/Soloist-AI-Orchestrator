"""Compares setups at equal compute.

The grid saves every try separately, so "what would one agent have done with this many
tokens?" can be answered for any amount by replaying the first few tries. No model runs here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from soloist.ledger import INPUT_WEIGHT, compute_units
from soloist.stopping import StopRule, never_stop
from soloist.tasks.answers import majority

Run = dict[str, Any]

_KINDS = {
    "gsm8k": "number",
    "bundle": "numbers",
    "chain": "numbers",
    "mbpp": "code",
    "musique": "span",
    "frames": "span",
}


@dataclass(frozen=True)
class Replay:
    correct: float
    partial: float
    cost: float
    tries: int
    agreement: float


def step_cost(step: Run, params_b: float, input_weight: float = INPUT_WEIGHT) -> float:
    return compute_units(params_b, step["prompt_tokens"], step["completion_tokens"], input_weight)


def run_cost(run: Run, input_weight: float = INPUT_WEIGHT) -> float:
    return compute_units(
        run["params_b"], run["prompt_tokens"], run["completion_tokens"], input_weight
    )


def replay_tries(
    run: Run,
    limit: int | None = None,
    budget: float | None = None,
    stop: StopRule = never_stop,
    input_weight: float = INPUT_WEIGHT,
) -> Replay:
    """Rerun the vote using only the tries that fit `limit`, `budget` and the stopping rule.

    The first try is always taken. After that a try is only taken when it fits the budget in
    full, so the single agent never gets more compute than the setup it is compared with.
    """
    kind = _KINDS[run["family"]]
    steps = run["trace"]
    limit = len(steps) if limit is None else min(limit, len(steps))
    answers, spent, winner, votes = [], 0.0, None, 0
    for step in steps[:limit]:
        cost = step_cost(step, run["params_b"], input_weight)
        if answers and budget is not None and spent + cost > budget + 1e-9:
            break
        spent += cost
        answer = step["answer"]
        answers.append(tuple(answer) if isinstance(answer, list) else answer)
        if kind == "code":
            if step.get("visible_check"):
                winner = len(answers) - 1
                break
            if winner is None and answer is not None:
                winner = len(answers) - 1
            continue
        winner, votes, runner_up = majority(kind, answers)
        if stop(votes, runner_up, len(answers), limit):
            break
    correct = steps[winner]["correct"] if winner is not None else 0.0
    partial = steps[winner].get("partial", correct) if winner is not None else 0.0
    return Replay(correct, partial, spent, len(answers), votes / len(answers) if votes else 0.0)


def index_runs(runs: Iterable[Run]) -> dict[tuple[str, str], dict[str, Run]]:
    """(task, model) -> setup -> run.

    A question is kept only when it went through every setup its model was tested with, so all
    setups of a model are always compared on the same questions.
    """
    table: dict[tuple[str, str], dict[str, Run]] = {}
    for run in runs:
        table.setdefault((run["task"], run["model"]), {})[run["setup"]] = run
    every: dict[str, set[str]] = {}
    for (_, model), setups in table.items():
        every.setdefault(model, set()).update(setups)
    return {key: s for key, s in sorted(table.items()) if set(s) == every[key[1]]}


def matched_table(runs: Iterable[Run], input_weight: float = INPUT_WEIGHT) -> pd.DataFrame:
    """One row per (question, model, multi-agent setup), beside one agent given equal compute."""
    rows = []
    for (task, model), setups in index_runs(runs).items():
        for name in ("team", "critic"):
            if name not in setups:
                continue
            run = setups[name]
            budget = run_cost(run, input_weight)
            alone = replay_tries(setups["tries"], budget=budget, input_weight=input_weight)
            rows.append(
                {
                    "task": task,
                    "family": run["family"],
                    "model": model,
                    "setup": name,
                    "correct": run["correct"],
                    "partial": run["partial"],
                    "cost": budget,
                    "solo_correct": setups["solo"]["correct"],
                    "solo_partial": setups["solo"]["partial"],
                    "solo_cost": run_cost(setups["solo"], input_weight),
                    "matched_correct": alone.correct,
                    "matched_partial": alone.partial,
                    "matched_cost": alone.cost,
                    "matched_tries": alone.tries,
                }
            )
    return pd.DataFrame(rows)


def setup_table(runs: Iterable[Run], input_weight: float = INPUT_WEIGHT) -> pd.DataFrame:
    """Accuracy and full cost of every setup, by model and task family."""
    rows = [
        {
            "family": run["family"],
            "model": model,
            "setup": name,
            "correct": run["correct"],
            "tokens": run["prompt_tokens"] + run["completion_tokens"],
            "read": run["prompt_tokens"],
            "written": run["completion_tokens"],
            "cost": run_cost(run, input_weight),
        }
        for (_, model), setups in index_runs(runs).items()
        for name, run in setups.items()
    ]
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(["family", "model", "setup"], sort=False)
    table = grouped.mean(numeric_only=True)
    table.insert(0, "n", grouped.size())
    table["cost_per_correct"] = table["cost"] / table["correct"].replace(0, np.nan)
    return table.reset_index()


def bootstrap(
    values: np.ndarray,
    groups: np.ndarray | None = None,
    statistic: Callable[[np.ndarray], float] = np.mean,
    draws: int = 4000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Estimate with a 95% interval. Rows in the same group are resampled together."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        index = rng.integers(0, len(values), (draws, len(values)))
        samples = [statistic(values[i]) for i in index]
    else:
        members = [np.flatnonzero(groups == g) for g in pd.unique(pd.Series(groups))]
        samples = [
            statistic(values[np.concatenate([members[j] for j in pick])])
            for pick in rng.integers(0, len(members), (draws, len(members)))
        ]
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(statistic(values)), float(low), float(high)


def structure_effect(
    table: pd.DataFrame, model: str, setup: str = "team", metric: str = "correct"
) -> dict[str, float]:
    """How much more a team gains on a bundle than on the chain made of the same questions."""
    part = table[(table["model"] == model) & (table["setup"] == setup)].copy()
    part["gain"] = part[metric] - part[f"matched_{metric}"]
    part["pair"] = part["task"].str.split("-").str[1]
    wide = part[part["family"].isin(["bundle", "chain"])].pivot(
        index="pair", columns="family", values="gain"
    )
    wide = wide.dropna()
    estimate, low, high = bootstrap((wide["bundle"] - wide["chain"]).to_numpy())
    return {"pairs": len(wide), "difference": estimate, "low": low, "high": high}
