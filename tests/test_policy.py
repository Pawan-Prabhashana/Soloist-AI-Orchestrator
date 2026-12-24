import numpy as np
import pytest

from soloist.router.policy import (
    Result,
    choose,
    frontier,
    mixing_line,
    oracle,
    price_for_budget,
    score,
    solo_first,
)

CHANCE = np.array([[0.9, 0.95], [0.2, 0.9], [0.5, 0.5]])
COST = np.array([[1.0, 10.0]] * 3)


def test_free_compute_buys_the_most_accurate_option():
    assert choose(CHANCE, COST, 0.0).tolist() == [1, 1, 0]


def test_price_removes_small_gains_first():
    assert choose(CHANCE, COST, 0.02).tolist() == [0, 1, 0]
    assert choose(CHANCE, COST, 1.0).tolist() == [0, 0, 0]


def test_solo_first_needs_a_clear_margin():
    assert solo_first(CHANCE, COST, 0.0, margin=0.1).tolist() == [0, 1, 0]
    assert solo_first(CHANCE, COST, 0.0, margin=0.8).tolist() == [0, 0, 0]


def test_oracle_takes_the_cheapest_right_answer():
    correct = np.array([[1, 1], [0, 1], [0, 0]])
    assert oracle(correct, COST).tolist() == [0, 1, 0]


def test_price_for_budget_meets_the_budget():
    rng = np.random.default_rng(0)
    chance = rng.random((400, 3))
    cost = np.array([[1.0, 5.0, 50.0]]).repeat(400, 0)
    for budget in (2.0, 8.0, 30.0):
        picks = choose(chance, cost, price_for_budget(chance, cost, budget))
        assert cost[np.arange(400), picks].mean() <= budget


def test_frontier_is_ordered_from_best_to_cheapest():
    correct = np.array([[1, 1], [0, 1], [0, 0]], dtype=float)
    results = [r for _, r in frontier(CHANCE, COST, correct, COST)]
    assert results[0].cost > results[-1].cost
    assert results[-1].share.tolist() == [1.0, 0.0]


def test_mixing_line_interpolates_between_fixed_options():
    fixed = [Result(0.6, 1.0, np.empty(0)), Result(0.8, 11.0, np.empty(0))]
    assert mixing_line(fixed, 6.0) == pytest.approx(0.7)
    assert mixing_line(fixed, 50.0) == pytest.approx(0.8)
    assert score(np.array([0, 1, 0]), CHANCE, COST).cost == pytest.approx(4.0)
