from concurrent.futures import ThreadPoolExecutor

import pytest

from soloist.ledger import BudgetExhausted, Ledger, compute_units, estimate_prompt_tokens
from soloist.types import Call


def test_compute_units_counts_prompt_and_completion():
    assert compute_units(2.0, prompt_tokens=400, completion_tokens=100) == pytest.approx(0.4)
    assert compute_units(2.0, 400, 100, input_weight=0) == pytest.approx(0.2)


def test_reservation_is_clipped_to_what_is_left():
    ledger = Ledger(budget=0.1)
    held = ledger.reserve(1.0, prompt_tokens=100, max_tokens=500)
    assert held.max_tokens == 75
    with pytest.raises(BudgetExhausted):
        ledger.reserve(1.0, prompt_tokens=100, max_tokens=500)


def test_settling_returns_the_unused_part():
    ledger = Ledger(budget=1.0)
    held = ledger.reserve(1.0, prompt_tokens=0, max_tokens=1000)
    assert ledger.remaining == pytest.approx(0)
    ledger.settle(held, Call("solo", "m", 1.0, 0, 200))
    assert ledger.remaining == pytest.approx(0.8)


def test_release_after_a_failed_call():
    ledger = Ledger(budget=1.0)
    ledger.release(ledger.reserve(1.0, 0, 500))
    assert ledger.remaining == pytest.approx(1.0)


def test_parallel_callers_cannot_overspend_together():
    ledger = Ledger(budget=1.0)

    def attempt(_):
        try:
            held = ledger.reserve(1.0, 0, 300, min_tokens=300)
        except BudgetExhausted:
            return 0
        ledger.settle(held, Call("worker", "m", 1.0, 0, held.max_tokens))
        return 1

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(attempt, range(32))) == 3
    assert ledger.spent <= 1.0


def test_unlimited_ledger_never_refuses():
    ledger = Ledger()
    assert ledger.reserve(70, 10_000, 10_000).max_tokens == 10_000


def test_prompt_estimate_covers_ordinary_english():
    text = "The quick brown fox jumps over the lazy dog. " * 20
    # about 200 real tokens
    assert estimate_prompt_tokens([{"role": "user", "content": text}]) > 220


def test_by_role_splits_the_bill():
    ledger = Ledger()
    for role, out in [("planner", 10), ("worker", 20), ("worker", 30)]:
        ledger.settle(ledger.reserve(1, 0, out), Call(role, "m", 1.0, 0, out))
    assert ledger.by_role()["worker"]["calls"] == 2
    assert ledger.by_role()["worker"]["completion_tokens"] == 50
