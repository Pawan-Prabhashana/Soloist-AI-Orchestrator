"""Turning predictions into choices.

A router is given, for every option, the chance it answers correctly and what it will cost.
It picks the option with the best `chance - price * cost`. The price says how many points of
accuracy one compute unit is worth, and tuning it on held-out data meets an average budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Result:
    accuracy: float
    cost: float
    share: np.ndarray


def choose(chance: np.ndarray, cost: np.ndarray, price: float) -> np.ndarray:
    """Best option per row. Ties go to the earlier column, so list cheap options first."""
    return np.argmax(chance - price * cost, axis=1)


def solo_first(chance: np.ndarray, cost: np.ndarray, price: float, margin: float = 0.0):
    """Column 0 is the default. Others are used only when their net gain clears `margin`."""
    value = chance - price * cost
    best = np.argmax(value, axis=1)
    gain = value[np.arange(len(value)), best] - value[:, 0]
    return np.where(gain > margin, best, 0)


def score(picks: np.ndarray, correct: np.ndarray, cost: np.ndarray) -> Result:
    rows = np.arange(len(picks))
    return Result(
        accuracy=float(correct[rows, picks].mean()),
        cost=float(cost[rows, picks].mean()),
        share=np.bincount(picks, minlength=correct.shape[1]) / len(picks),
    )


def price_grid(cost: np.ndarray, points: int = 200) -> np.ndarray:
    """Prices from free to so high that the cheapest option always wins."""
    typical = float(np.median(cost[cost > 0]))
    return np.concatenate([[0.0], np.geomspace(1e-5, 1e3, points) / max(typical, 1e-9)])


def frontier(
    chance: np.ndarray, predicted_cost: np.ndarray, correct: np.ndarray, cost: np.ndarray
) -> list[tuple[float, Result]]:
    """The accuracy and cost reached at every price."""
    return [
        (price, score(choose(chance, predicted_cost, price), correct, cost))
        for price in price_grid(predicted_cost)
    ]


def price_for_budget(chance: np.ndarray, predicted_cost: np.ndarray, budget: float) -> float:
    """Lowest price whose predicted average spend fits the budget."""
    rows = np.arange(len(chance))
    for price in price_grid(predicted_cost):
        picks = choose(chance, predicted_cost, price)
        if predicted_cost[rows, picks].mean() <= budget:
            return float(price)
    return float("inf")


def oracle(correct: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Cheapest option that is right, or the cheapest overall when none is. Sees the answers."""
    penalised = np.where(correct > 0, cost, cost + cost.max() * 10 + 1)
    return np.argmin(penalised, axis=1)


def mixing_line(results: list[Result], cost: float) -> float:
    """Best accuracy at `cost` from randomly mixing fixed options.

    A router is only useful above this line: anyone can flip a weighted coin between two
    models without looking at the question.
    """
    points = sorted((r.cost, r.accuracy) for r in results)
    best = max((a for c, a in points if c <= cost), default=0.0)
    for c1, a1 in points:
        for c2, a2 in points:
            if c1 <= cost <= c2 and c2 > c1:
                best = max(best, a1 + (a2 - a1) * (cost - c1) / (c2 - c1))
    return best
