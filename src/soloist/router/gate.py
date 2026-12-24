"""The gate: after one agent has answered, is anything else worth paying for?

Soloist always starts with one agent on the smallest model. The gate then looks at the question
and at how sure that first attempt was, and predicts for every possible next move the chance of
a correct answer and the extra compute. It stays solo unless some move wins by a clear margin.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

STAY = "stay"
FORMAT = 1


@dataclass(frozen=True)
class Forecast:
    """Predictions for one question. `chance[0]` and `cost[0]` belong to staying solo."""

    moves: tuple[str, ...]
    chance: np.ndarray
    cost: np.ndarray

    def decide(self, price: float, margin: float = 0.0, budget: float = float("inf")):
        """Return the chosen move and its predicted net gain over staying solo."""
        value = self.chance - price * self.cost
        value = np.where(self.cost <= budget, value, -np.inf)
        value[0] = self.chance[0]
        best = int(np.argmax(value))
        gain = float(value[best] - value[0])
        return (self.moves[best], gain) if gain > margin else (STAY, 0.0)


class Gate:
    """One logistic model per move for accuracy, one ridge model per move for cost.

    The weights are plain arrays in a JSON file. Loading a gate never unpickles anything, so a
    downloaded gate cannot run code.
    """

    def __init__(self, moves: Sequence[str], weights: dict[str, np.ndarray], meta: dict):
        self.moves = tuple(moves)
        self.weights = {k: np.asarray(v, dtype=float) for k, v in weights.items()}
        self.meta = meta

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        correct: np.ndarray,
        cost: np.ndarray,
        moves: Sequence[str],
        strength: float = 0.1,
        meta: dict | None = None,
    ) -> Gate:
        """`correct` and `cost` have one column per move. Column 0 is staying solo, cost 0."""
        if moves[0] != STAY:
            raise ValueError("the first move must be to stay solo")
        centre, spread = x.mean(0), x.std(0)
        spread = np.where(spread > 1e-9, spread, 1.0)
        z = (x - centre) / spread
        accuracy, tokens = [], []
        for j in range(len(moves)):
            accuracy.append(_fit_chance(z, correct[:, j], strength))
            ridge = Ridge(alpha=5.0).fit(z, np.log(cost[:, j] + 1e-4))
            tokens.append(np.append(ridge.coef_, ridge.intercept_))
        # exp of a mean log underestimates the mean, so rescale each move to its average cost
        raw = np.exp(np.hstack([z, np.ones((len(z), 1))]) @ np.array(tokens).T)
        scale = cost.mean(0) / raw.mean(0)
        weights = {
            "centre": centre,
            "spread": spread,
            "accuracy": np.array(accuracy),
            "tokens": np.array(tokens),
            "scale": scale,
        }
        return cls(moves, weights, meta or {})

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.atleast_2d(x)
        z = (x - self.weights["centre"]) / self.weights["spread"]
        z = np.clip(z, -4, 4)
        design = np.hstack([z, np.ones((len(z), 1))])
        chance = 1 / (1 + np.exp(-design @ self.weights["accuracy"].T))
        cost = np.exp(design @ self.weights["tokens"].T) * self.weights["scale"]
        cost[:, 0] = 0.0
        return chance, cost

    def forecast(self, x: np.ndarray) -> Forecast:
        chance, cost = self.predict(x)
        return Forecast(self.moves, chance[0], cost[0])

    def save(self, path: str | Path) -> None:
        body = {
            "format": FORMAT,
            "moves": self.moves,
            "weights": {k: np.round(v, 6).tolist() for k, v in self.weights.items()},
            "meta": self.meta,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(body, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Gate:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        if body.get("format") != FORMAT:
            raise ValueError(f"{path} is not a gate file this version can read")
        return cls(body["moves"], body["weights"], body["meta"])


def _fit_chance(z: np.ndarray, y: np.ndarray, strength: float) -> np.ndarray:
    """Logistic weights with the intercept last. Falls back to a constant for one-class data."""
    if len(np.unique(y)) < 2:
        rate = (y.sum() + 1) / (len(y) + 2)
        return np.append(np.zeros(z.shape[1]), np.log(rate / (1 - rate)))
    model = LogisticRegression(C=strength, max_iter=1000).fit(z, y)
    return np.append(model.coef_[0], model.intercept_[0])
