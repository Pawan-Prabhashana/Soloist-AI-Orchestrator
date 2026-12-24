"""The live orchestrator: one agent first, more only when the gate expects them to pay off."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from soloist.ledger import Ledger
from soloist.llm import ChatModel, Session
from soloist.router.features import question_features, signal_features
from soloist.router.gate import STAY, Gate
from soloist.setups import run_critic, run_solo, run_team, run_tries
from soloist.stopping import lead_of
from soloist.types import Outcome, Task


@dataclass
class Decision:
    """Why the run went the way it did, in numbers a person can check."""

    move: str
    predicted_gain: float
    options: list[dict[str, float | str]] = field(default_factory=list)
    kept_first_answer: bool = True


@dataclass
class Report:
    outcome: Outcome
    decision: Decision
    ledger: Ledger

    @property
    def answer(self):
        return self.outcome.answer


def split_move(move: str) -> tuple[str, str]:
    """A move is written as model/setup, for example qwen3.5-2b/team."""
    model, _, setup = move.rpartition("/")
    return model, setup


class Soloist:
    """Answers a task within a budget, starting solo on the smallest model.

    `price` is how much expected accuracy one compute unit has to buy, and `margin` is how far
    ahead another move has to be before it replaces the single agent. Both default to the
    values stored with the gate.
    """

    def __init__(
        self,
        models: Mapping[str, ChatModel],
        gate: Gate,
        *,
        price: float | None = None,
        margin: float | None = None,
        tries: int = 5,
        lead: int = 2,
        seed: int = 0,
    ):
        if not models:
            raise ValueError("Soloist needs at least one model")
        self.models = dict(models)
        self.first = min(self.models.values(), key=lambda m: m.params_b)
        self.gate = gate
        self.price = gate.meta.get("price", 0.05) if price is None else price
        self.margin = gate.meta.get("margin", 0.0) if margin is None else margin
        self.tries = tries
        self.lead = lead
        self.seed = seed

    def run(self, task: Task, budget: float | None = None) -> Report:
        ledger = Ledger(budget)
        opening = Session(self.first, ledger, self.seed)
        first = run_solo(task, opening)
        if first.stop_reason == "budget":
            return Report(first, Decision(STAY, 0.0), ledger)

        x = np.concatenate([question_features(task), signal_features(first.signals)])
        forecast = self.gate.forecast(x)
        usable = np.array([m == STAY or split_move(m)[0] in self.models for m in forecast.moves])
        chance = np.where(usable, forecast.chance, -np.inf)
        forecast = replace(forecast, chance=chance)
        move, gain = forecast.decide(self.price, self.margin, ledger.remaining)
        options = [
            {"move": m, "chance": round(float(p), 4), "extra_cost": round(float(c), 4)}
            for m, p, c, ok in zip(forecast.moves, forecast.chance, forecast.cost, usable)
            if ok
        ]
        decision = Decision(move, gain, options)
        if move == STAY:
            first.stop_reason = "one agent is enough"
            return Report(first, decision, ledger)

        second = self._escalate(task, move, opening)
        if second.answer is None:
            first.calls = ledger.calls
            first.stop_reason = f"{move} gave no answer, kept the first one"
            return Report(first, decision, ledger)
        decision.kept_first_answer = False
        second.calls = ledger.calls
        return Report(second, decision, ledger)

    def _escalate(self, task: Task, move: str, opening: Session) -> Outcome:
        name, setup = split_move(move)
        model = self.models[name]
        # staying on the first model reuses its session, so its attempt is not paid for twice
        same = model is self.first
        session = opening if same else Session(model, opening.ledger, self.seed)
        if setup == "tries":
            return run_tries(task, session, self.tries, lead_of(self.lead))
        return {"solo": run_solo, "team": run_team, "critic": run_critic}[setup](task, session)
