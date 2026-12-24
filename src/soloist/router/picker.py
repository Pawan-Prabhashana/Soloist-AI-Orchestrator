"""Trains and tests model pickers on SPROUT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from soloist.ledger import INPUT_WEIGHT
from soloist.router import policy, sprout
from soloist.router.sprout import LLAMA, SHORT, Outcomes

BIG = "wxai-llama-3-3-70b-instruct"


def predicted_cost(data: Outcomes, tokens: np.ndarray, sizes: dict[str, float]) -> np.ndarray:
    """Cost known before running anything: real prompt length, predicted reply length."""
    size = np.array([sizes[m] for m in data.models])
    return size * (tokens + INPUT_WEIGHT * data.prompt_tokens) / 1000.0


def fixed_rows(data: Outcomes, cost: np.ndarray) -> dict[str, policy.Result]:
    return {
        SHORT[m]: policy.score(np.full(len(data), j), data.correct, cost)
        for j, m in enumerate(data.models)
    }


def evaluate(
    name: str,
    predict,
    validation: Outcomes,
    test: Outcomes,
    budgets: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75),
) -> dict[str, Any]:
    """Tune the price on validation, then report accuracy and spend on test.

    Budgets are shares of what always using the 70B model costs.
    """
    pool = list(LLAMA)
    columns = [validation.models.index(m) for m in pool]
    val, tst = validation.pick(pool), test.pick(pool)
    val_cost, test_cost = val.cost(LLAMA), tst.cost(LLAMA)
    val_chance, val_tokens = (a[:, columns] for a in predict(val.prompts))
    chance, tokens = (a[:, columns] for a in predict(tst.prompts))
    val_guess = predicted_cost(val, val_tokens, LLAMA)
    guess = predicted_cost(tst, tokens, LLAMA)

    fixed = fixed_rows(tst, test_cost)
    big = fixed[SHORT[BIG]]
    big_val = float(val_cost[:, pool.index(BIG)].mean())
    best = policy.score(policy.oracle(tst.correct, test_cost), tst.correct, test_cost)

    sweep = policy.frontier(val_chance, val_guess, val.correct, val_cost)
    rows = []
    for share in budgets:
        fits = [(r.accuracy, price) for price, r in sweep if r.cost <= share * big_val]
        if not fits:
            continue
        price = max(fits)[1]
        picks = policy.choose(chance, guess, price)
        got = policy.score(picks, tst.correct, test_cost)
        rows.append(
            {
                "budget": share,
                "price": price,
                "accuracy": got.accuracy,
                "cost_share": got.cost / big.cost,
                "mixing_line": policy.mixing_line(list(fixed.values()), got.cost),
                "share": dict(zip([SHORT[m] for m in pool], got.share.round(4).tolist())),
            }
        )
    curve = policy.frontier(chance, guess, tst.correct, test_cost)
    return {
        "router": name,
        "test_prompts": len(tst),
        "auc": {SHORT[m]: _auc(tst.correct[:, j], chance[:, j]) for j, m in enumerate(pool)},
        "fixed": {
            k: {"accuracy": r.accuracy, "cost_share": r.cost / big.cost} for k, r in fixed.items()
        },
        "oracle": {"accuracy": best.accuracy, "cost_share": best.cost / big.cost},
        "budgets": rows,
        "curve": [[r.cost / big.cost, r.accuracy] for _, r in curve],
    }


def _auc(truth: np.ndarray, chance: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(truth, chance))


def load_splits() -> tuple[Outcomes, Outcomes, Outcomes]:
    train, validation, test = (sprout.load(s) for s in ("train", "validation", "test"))
    return (
        sprout.without_overlap(train, validation, test),
        sprout.without_overlap(validation, test),
        test,
    )


def save_report(report: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
