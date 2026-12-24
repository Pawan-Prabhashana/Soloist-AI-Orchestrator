import numpy as np
import pytest

from soloist.router.features import QUESTION_FEATURES, question_features, signal_features
from soloist.router.gate import STAY, Forecast, Gate
from soloist.types import Task

MOVES = (STAY, "tries", "team")


def _data(n=600, seed=0):
    """Solo is right when x0 is high. The team only helps when x1 is high."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    solo = rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 0]))
    team = rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 1]))
    correct = np.stack([solo, solo, team], 1).astype(float)
    cost = np.stack([np.zeros(n), np.full(n, 0.5), np.full(n, 1.0)], 1)
    return x, correct, cost


def test_gate_learns_when_to_escalate():
    gate = Gate.fit(*_data(), MOVES)
    assert gate.forecast(np.array([2.0, 2.0])).decide(price=0.2)[0] == STAY
    assert gate.forecast(np.array([-2.0, 2.0])).decide(price=0.2)[0] == "team"
    assert gate.forecast(np.array([-2.0, -2.0])).decide(price=0.2)[0] == STAY


def test_cost_predictions_match_the_average():
    x, correct, cost = _data()
    _, predicted = Gate.fit(x, correct, cost, MOVES).predict(x)
    assert predicted.mean(0) == pytest.approx([0, 0.5, 1.0], rel=0.05)


def test_unaffordable_moves_are_never_chosen():
    forecast = Forecast(MOVES, np.array([0.1, 0.5, 0.9]), np.array([0.0, 0.5, 1.0]))
    assert forecast.decide(price=0.0)[0] == "team"
    assert forecast.decide(price=0.0, budget=0.7)[0] == "tries"
    assert forecast.decide(price=0.0, budget=0.1) == (STAY, 0.0)


def test_margin_makes_solo_the_default():
    forecast = Forecast(MOVES, np.array([0.5, 0.52, 0.55]), np.array([0.0, 0.1, 0.1]))
    assert forecast.decide(price=0.0, margin=0.1)[0] == STAY


def test_gate_round_trips_through_json(tmp_path):
    x, correct, cost = _data()
    gate = Gate.fit(x, correct, cost, MOVES, meta={"price": 0.1})
    gate.save(tmp_path / "gate.json")
    loaded = Gate.load(tmp_path / "gate.json")
    assert loaded.meta == {"price": 0.1}
    assert np.allclose(loaded.predict(x)[0], gate.predict(x)[0], atol=1e-4)


def test_first_move_must_be_staying_solo():
    with pytest.raises(ValueError):
        Gate.fit(*_data(), ("team", STAY, "tries"))


def test_question_features_see_the_dependency_between_parts():
    bundle = Task("b", "bundle", "Question 1: a 3?\n\nQuestion 2: b 4?", (1.0, 2.0), "numbers")
    chain = Task(
        "c",
        "chain",
        "Question 1: a 3?\n\nQuestion 2: b [the answer to Question 1]?",
        (1.0, 2.0),
        "numbers",
    )
    links, asks = QUESTION_FEATURES.index("links"), QUESTION_FEATURES.index("asks")
    assert question_features(bundle)[links] == 0
    assert question_features(chain)[links] == 1
    assert question_features(bundle)[asks] == question_features(chain)[asks] == 2


def test_missing_signals_get_neutral_values():
    assert np.isfinite(signal_features({"confidence": None, "min_logprob": float("nan")})).all()
