import pytest

from soloist.ledger import Ledger
from soloist.llm import ScriptedChat, Session
from soloist.setups import SETUPS, run_critic, run_solo, run_team, run_tries
from soloist.setups.solo import SYSTEM, WORKING
from soloist.setups.team import WORKER, parse_plan
from soloist.stopping import decided, lead_of
from soloist.types import Task

SUM = Task("t", "gsm8k", "What is 2 + 2?", 4.0, "number")
PAIR = Task("p", "bundle", "Answer all 2 questions.", (4.0, 6.0), "numbers")
CODE = Task(
    "c",
    "mbpp",
    "Write f.",
    None,
    "code",
    {"tests": ["assert f(2) == 4"], "visible_tests": ["assert f(2) == 4"]},
)


def session(replies, **kwargs):
    return Session(ScriptedChat(replies), Ledger(**kwargs))


def test_solo_makes_one_call():
    out = run_solo(SUM, session(["Answer: 4"]))
    assert (out.answer, len(out.calls)) == (4.0, 1)


def test_single_agents_and_workers_get_the_same_working_rule():
    assert WORKING in SYSTEM
    assert WORKING in WORKER


def test_tries_take_the_majority():
    out = run_tries(SUM, session(["Answer: 5", "Answer: 4", "Answer: 4"]), n=3)
    assert out.answer == 4.0
    assert len(out.calls) == 3
    assert out.signals["agreement"] == pytest.approx(2 / 3)


def test_tries_stop_early_when_they_agree():
    out = run_tries(SUM, session(["Answer: 4"] * 5), n=5, should_stop=lead_of(2))
    assert len(out.calls) == 2
    assert out.stop_reason == "tries agree"


def test_code_tries_stop_at_the_first_pass():
    bad = "```python\ndef f(x):\n    return 0\n```"
    good = "```python\ndef f(x):\n    return x * x\n```"
    out = run_tries(CODE, session([bad, good, bad]), n=3)
    assert "x * x" in out.answer
    assert len(out.calls) == 2


def test_team_pays_for_every_message():
    replies = ['["2+2", "3+3"]', "It is 4", "It is 6", "Answer: 4, 6"]
    out = run_team(PAIR, session(replies))
    assert out.answer == (4.0, 6.0)
    assert [c.role for c in out.calls] == ["planner", "worker", "worker", "combiner"]
    combiner = out.calls[-1]
    assert combiner.prompt_tokens > sum(c.completion_tokens for c in out.calls[1:3])


def test_team_falls_back_to_one_worker_when_the_plan_is_unreadable():
    out = run_team(PAIR, session(["no plan", "4 and 6", "Answer: 4, 6"]))
    assert out.signals == {"parts": 1.0, "plan_failed": 1.0}


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ('```json\n["a", "b"]\n```', ["a", "b"]),
        ("1. first\n2) second", ["first", "second"]),
        ('[{"task": "a"}, {"task": "b"}]', ["a", "b"]),
        ('["a","b","c","d","e","f"]', ["a", "b", "c", "d"]),
        ('{"part one": "a", "part two": "b"}', ["a", "b"]),
        (
            '{"Find the total cost of pens", "Find the total cost of ink"}',
            ["Find the total cost of pens", "Find the total cost of ink"],
        ),
        ("nothing here", []),
    ],
)
def test_parse_plan(text, parts):
    assert parse_plan(text) == parts


def test_critic_approval_ends_the_run():
    out = run_critic(SUM, session(["Answer: 4", "APPROVE"]))
    assert (out.answer, out.stop_reason, len(out.calls)) == (4.0, "approved", 2)


def test_critic_objection_triggers_a_revision():
    out = run_critic(SUM, session(["Answer: 5", "REVISE: 2+2 is 4", "Answer: 4"]))
    assert (out.answer, out.stop_reason) == (4.0, "revised")


def test_unreadable_revision_keeps_the_draft():
    out = run_critic(SUM, session(["Answer: 4", "REVISE: hmm", "I am not sure"]))
    assert out.answer == 4.0


@pytest.mark.parametrize("name", SETUPS)
@pytest.mark.parametrize("budget", [0.02, 0.08, 0.2, 0.6])
def test_no_setup_ever_exceeds_its_budget(name, budget):
    chatty = session(lambda messages: "word " * 300 + "Answer: 4", budget=budget)
    SETUPS[name](SUM, chatty)
    assert chatty.ledger.spent <= budget


def test_decided_means_the_rest_cannot_matter():
    assert decided(votes=3, runner_up=0, taken=3, limit=5)
    assert not decided(votes=2, runner_up=1, taken=3, limit=5)
    assert not decided(votes=2, runner_up=0, taken=3, limit=5)
