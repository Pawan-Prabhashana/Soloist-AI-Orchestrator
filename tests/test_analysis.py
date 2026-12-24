import numpy as np
import pytest

from soloist.bench.analysis import bootstrap, index_runs, matched_table, replay_tries
from soloist.stopping import lead_of


def _step(answer, correct, out=100, **extra):
    return {
        "answer": answer,
        "correct": correct,
        "prompt_tokens": 0,
        "completion_tokens": out,
        **extra,
    }


def _run(setup, trace, family="gsm8k", task="t", correct=1.0):
    out = sum(s["completion_tokens"] for s in trace)
    return {
        "task": task,
        "family": family,
        "model": "m",
        "params_b": 1.0,
        "setup": setup,
        "correct": correct,
        "partial": correct,
        "prompt_tokens": 0,
        "completion_tokens": out,
        "trace": trace,
    }


TRIES = _run("tries", [_step(5, 0), _step(4, 1), _step(4, 1), _step(4, 1)])


def test_replay_respects_the_budget_and_never_goes_over():
    assert replay_tries(TRIES, budget=0.10).tries == 1
    assert replay_tries(TRIES, budget=0.29).tries == 2
    third = replay_tries(TRIES, budget=0.30)
    assert (third.tries, third.correct) == (3, 1)


def test_first_try_is_taken_even_when_the_budget_is_tiny():
    assert replay_tries(TRIES, budget=0.01).tries == 1


def test_replay_can_stop_on_agreement():
    out = replay_tries(TRIES, stop=lead_of(2))
    assert (out.tries, out.correct) == (4, 1)


def test_code_replay_stops_at_the_first_visible_pass():
    trace = [
        _step("a", 0, visible_check=False),
        _step("b", 1, visible_check=True),
        _step("c", 0, visible_check=True),
    ]
    out = replay_tries(_run("tries", trace, family="mbpp"))
    assert (out.tries, out.correct) == (2, 1)


def test_incomplete_questions_are_left_out():
    solo = _run("solo", [_step(4, 1)])
    other = _run("solo", [_step(4, 1)], task="u")
    assert list(index_runs([solo, TRIES, other])) == [("t", "m")]


def test_matched_table_gives_the_single_agent_no_extra_compute():
    solo = _run("solo", [_step(5, 0)], correct=0.0)
    team = _run("team", [_step(None, 0, 350)], correct=0.0)
    critic = _run("critic", [_step(None, 0, 150)], correct=0.0)
    table = matched_table([solo, TRIES, team, critic]).set_index("setup")
    assert table.loc["team", "matched_tries"] == 3
    assert table.loc["critic", "matched_tries"] == 1
    assert (table["matched_cost"] <= table["cost"]).all()


def test_bootstrap_interval_contains_the_mean_and_widens_with_groups():
    values = np.repeat([0.0, 1.0, 1.0, 0.0, 1.0, 0.0], 20)
    mean, low, high = bootstrap(values)
    assert low < mean < high
    assert mean == pytest.approx(0.5)
    _, glow, ghigh = bootstrap(values, groups=np.repeat(np.arange(6), 20))
    assert ghigh - glow > high - low
