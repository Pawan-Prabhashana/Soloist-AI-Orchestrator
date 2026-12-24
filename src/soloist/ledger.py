"""Token accounting and hard budgets.

Cost is measured in compute units (CU). One CU is the work of generating 1,000 tokens
with a one-billion-parameter model, so a call costs

    params_b * (completion_tokens + input_weight * prompt_tokens) / 1000

Prompt tokens are cheaper than generated ones but never free: a team pays for every message
its members read, not just the ones they write.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass

from soloist.types import Call

INPUT_WEIGHT = 0.25
CHARS_PER_TOKEN = 2.5
MESSAGE_OVERHEAD = 16


class BudgetExhausted(RuntimeError):
    """Raised before a call that the remaining budget cannot cover."""


def compute_units(
    params_b: float,
    prompt_tokens: float,
    completion_tokens: float,
    input_weight: float = INPUT_WEIGHT,
) -> float:
    return params_b * (completion_tokens + input_weight * prompt_tokens) / 1000.0


def call_cost(call: Call, input_weight: float = INPUT_WEIGHT) -> float:
    return compute_units(call.params_b, call.prompt_tokens, call.completion_tokens, input_weight)


def estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """Deliberate over-estimate, so a reservation covers the real prompt."""
    size = sum(len(m["content"].encode("utf-8")) for m in messages)
    return int(size / CHARS_PER_TOKEN) + MESSAGE_OVERHEAD * len(messages)


@dataclass(frozen=True)
class Reservation:
    units: float
    max_tokens: int


class Ledger:
    """Records every call and refuses the ones that would break the budget.

    Parallel workers share one ledger, so a call reserves its worst case up front and
    settles for what it actually used. Without the reservation, three workers could each
    see enough budget for one call and overspend together.
    """

    def __init__(self, budget: float | None = None, input_weight: float = INPUT_WEIGHT):
        if budget is not None and budget <= 0:
            raise ValueError("budget must be positive")
        self.budget = budget
        self.input_weight = input_weight
        self.calls: list[Call] = []
        self._reserved = 0.0
        self._lock = threading.Lock()

    @property
    def spent(self) -> float:
        return sum(call_cost(c, self.input_weight) for c in self.calls)

    @property
    def remaining(self) -> float:
        if self.budget is None:
            return float("inf")
        return self.budget - self.spent - self._reserved

    def reserve(
        self, params_b: float, prompt_tokens: int, max_tokens: int, min_tokens: int = 32
    ) -> Reservation:
        """Hold room for a call, shortening it if the budget only covers part of it."""
        with self._lock:
            if self.budget is None:
                return Reservation(0.0, max_tokens)
            room = self.remaining * 1000.0 / params_b - self.input_weight * prompt_tokens
            allowed = min(max_tokens, int(room))
            if allowed < min(min_tokens, max_tokens):
                raise BudgetExhausted(
                    f"{self.remaining:.3f} CU left, not enough for {prompt_tokens} prompt tokens "
                    f"on a {params_b:g}B model"
                )
            units = compute_units(params_b, prompt_tokens, allowed, self.input_weight)
            self._reserved += units
            return Reservation(units, allowed)

    def settle(self, reservation: Reservation, call: Call) -> None:
        with self._lock:
            self._reserved -= reservation.units
            self.calls.append(call)

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            self._reserved -= reservation.units

    def by_role(self) -> dict[str, dict[str, float]]:
        table: dict[str, dict[str, float]] = defaultdict(
            lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "units": 0.0}
        )
        for call in self.calls:
            row = table[call.role]
            row["calls"] += 1
            row["prompt_tokens"] += call.prompt_tokens
            row["completion_tokens"] += call.completion_tokens
            row["units"] += call_cost(call, self.input_weight)
        return dict(table)
