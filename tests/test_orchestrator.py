import numpy as np
import pytest

from soloist.llm import ScriptedChat
from soloist.orchestrator import Soloist
from soloist.router.features import QUESTION_FEATURES, SIGNAL_FEATURES
from soloist.router.gate import STAY, Gate
from soloist.types import Task

SUM = Task("t", "gsm8k", "What is 2 + 2?", 4.0, "number")
WIDTH = len(QUESTION_FEATURES) + len(SIGNAL_FEATURES)


def gate_with(chances: dict[str, float], costs: dict[str, float]) -> Gate:
    """A gate that always predicts the given numbers."""
    moves = [STAY, *[m for m in chances if m != STAY]]

    def constant(values):
        rows = np.zeros((len(moves), WIDTH + 1))
        rows[:, -1] = values
        return rows

    p = np.array([chances[m] for m in moves])
    weights = {
        "centre": np.zeros(WIDTH),
        "spread": np.ones(WIDTH),
        "accuracy": constant(np.log(p / (1 - p))),
        "tokens": constant([np.log(costs.get(m, 1e-6)) for m in moves]),
        "scale": np.ones(len(moves)),
    }
    return Gate(moves, weights, {"price": 0.1, "margin": 0.02})


def test_a_confident_gate_makes_exactly_one_call():
    small = ScriptedChat(["Answer: 4"], "small", 0.8)
    gate = gate_with({STAY: 0.95, "small/tries": 0.96}, {"small/tries": 1.0})
    report = Soloist({"small": small}, gate).run(SUM)
    assert report.answer == 4.0
    assert len(report.ledger.calls) == 1
    assert report.decision.move == STAY


def test_escalating_to_tries_keeps_the_first_attempt():
    small = ScriptedChat(["Answer: 4", "Answer: 4"], "small", 0.8)
    gate = gate_with({STAY: 0.3, "small/tries": 0.9}, {"small/tries": 0.5})
    report = Soloist({"small": small}, gate).run(SUM)
    # two agreeing tries, and the first of them is the attempt solo already made
    assert len(small.seen) == len(report.ledger.calls) == 2
    assert report.outcome.stop_reason == "tries agree"


def test_escalating_to_a_bigger_model_puts_both_on_one_bill():
    models = {
        "small": ScriptedChat(["Answer: 5"], "small", 0.8),
        "big": ScriptedChat(["Answer: 4"], "big", 4.0),
    }
    gate = gate_with({STAY: 0.2, "big/solo": 0.9}, {"big/solo": 0.5})
    report = Soloist(models, gate).run(SUM)
    assert report.answer == 4.0
    assert [c.model for c in report.ledger.calls] == ["small", "big"]


def test_moves_that_need_a_missing_model_are_skipped():
    small = ScriptedChat(["Answer: 4"], "small", 0.8)
    gate = gate_with({STAY: 0.2, "big/solo": 0.99}, {"big/solo": 0.1})
    report = Soloist({"small": small}, gate).run(SUM)
    assert report.decision.move == STAY
    assert [o["move"] for o in report.decision.options] == [STAY]


def test_first_answer_is_kept_when_the_escalation_returns_nothing():
    models = {
        "small": ScriptedChat(["Answer: 4"], "small", 0.8),
        "big": ScriptedChat(["I cannot say"], "big", 4.0),
    }
    gate = gate_with({STAY: 0.2, "big/solo": 0.9}, {"big/solo": 0.1})
    report = Soloist(models, gate).run(SUM)
    assert report.answer == 4.0
    assert report.decision.kept_first_answer


@pytest.mark.parametrize("budget", [0.05, 0.3, 0.8, 2.0])
@pytest.mark.parametrize("move", ["small/tries", "small/critic", "small/team"])
def test_the_whole_run_stays_inside_the_budget(budget, move):
    small = ScriptedChat(lambda messages: "word " * 250 + "Answer: 4", "small", 0.8)
    gate = gate_with({STAY: 0.1, move: 0.9}, {move: 0.01})
    report = Soloist({"small": small}, gate).run(SUM, budget=budget)
    assert report.ledger.spent <= budget
