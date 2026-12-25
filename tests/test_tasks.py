import pytest

from soloist.tasks.answers import (
    answer_format,
    extract,
    grade,
    majority,
    partial_credit,
    visible_check,
)
from soloist.tasks.linked import build_pairs
from soloist.tasks.sandbox import run_python
from soloist.tasks.wiki import article_title, bm25_top, passages
from soloist.types import Task


@pytest.mark.parametrize(
    ("kind", "text", "expected"),
    [
        ("number", "so 3 + 4 = 7\nAnswer: 7", 7.0),
        ("number", "**Answer: $1,250.50**", 1250.5),
        ("number", "Answer: 18 dollars", 18.0),
        ("number", r"thus \boxed{42}", 42.0),
        ("number", "it must be 12.", 12.0),
        ("number", "no idea", None),
        ("numbers", "Answer: 3, 1,200, -4", (3.0, 1200.0, -4.0)),
        ("numbers", "Answer: 3,12,4", (3.0, 12.0, 4.0)),
        ("numbers", "**Answer 1:** 1,200\nAnswer 2: $5 each", (1200.0, 5.0)),
        ("numbers", "Answer to Question 1: 7\nAnswer 3: 9", (7.0, None, 9.0)),
        ("numbers", "Answers: 5 and 6", (5.0, 6.0)),
        ("numbers", "I got lost", None),
        ("span", "Answer: Steve Hillage.", "Steve Hillage"),
        ("span", "Steve Hillage", None),
        ("code", "Here:\n```python\ndef f():\n    return 1\n```", "def f():\n    return 1"),
        ("code", "sorry", None),
    ],
)
def test_extract(kind, text, expected):
    assert extract(kind, text) == expected


def test_each_question_gets_its_own_answer_line():
    pair = Task(
        "t", "bundle", "Answer all 2 questions.\n\nQuestion 1: a\n\nQuestion 2: b", (), "numbers"
    )
    assert answer_format(pair).endswith("Answer 1: <number>\nAnswer 2: <number>")


def test_answers_with_gaps_can_be_voted_on():
    assert majority("numbers", [(1.0, None), (1.0, 2.0), (1.0, 2.0)]) == (1, 2, 1)


def test_list_answers_need_every_position():
    task = Task("t", "bundle", "", (1.0, 2.0, 3.0), "numbers")
    assert grade(task, (1.0, 2.0, 3.0)) == 1
    assert grade(task, (1.0, 2.0, 4.0)) == 0
    assert grade(task, (1.0, 2.0)) == 0
    assert partial_credit(task, (1.0, 2.0, 4.0)) == pytest.approx(2 / 3)


def test_span_grading_accepts_aliases_and_rejects_rambling():
    task = Task("t", "musique", "", "The Beatles", "span", {"aliases": ["Fab Four"]})
    assert grade(task, "beatles") == 1
    assert grade(task, "the band The Beatles") == 1
    assert grade(task, "fab four") == 1
    assert grade(task, "either the Beatles or the Rolling Stones or possibly the Who") == 0


def test_majority_ignores_blanks_and_breaks_ties_by_order():
    assert majority("number", [None, 2.0, 3.0, 3.0]) == (2, 2, 1)
    assert majority("number", [5.0, 6.0]) == (0, 1, 1)
    assert majority("number", [None, None]) == (None, 0, 0)


def test_sandbox_passes_fails_and_times_out():
    code = "def add(a, b):\n    return a + b"
    assert run_python(code, ["assert add(1, 2) == 3"]).passed
    assert "AssertionError" in run_python(code, ["assert add(1, 2) == 4"]).error
    assert run_python("while True: pass", [], timeout=1).error == "timed out"


def test_early_exit_does_not_count_as_a_pass():
    assert not run_python("import sys; sys.exit(0)", ["assert False"]).passed


def test_visible_check_only_uses_the_test_in_the_prompt():
    meta = {
        "tests": ["assert f(1) == 1", "assert f(2) == 4"],
        "visible_tests": ["assert f(1) == 1"],
    }
    task = Task("t", "mbpp", "", None, "code", meta)
    wrong = "def f(x):\n    return x"
    assert visible_check(task, wrong) is True
    assert grade(task, wrong) == 0
    assert visible_check(Task("t", "gsm8k", "", 1.0), 1.0) is None
    assert visible_check(Task("t", "ask", "", None, "code"), wrong) is None


def _pool():
    # question i holds the number i + 2 and answers i + 3, so chains always exist
    return [(f"A box holds {i + 2} pens. Add one pen. How many?", float(i + 3)) for i in range(60)]


def test_pairs_differ_only_in_the_link():
    pairs = build_pairs(_pool(), 6, lengths=(2, 3, 4), seed=1)
    for number, (bundle, chain) in enumerate(pairs):
        assert bundle.gold == chain.gold
        assert bundle.meta["length"] == [2, 3, 4][number % 3] == len(bundle.gold)
        restored = chain.prompt
        for position in range(1, len(chain.gold)):
            link = f"[the answer to Question {position}]"
            assert restored.count(link) == 1
            restored = restored.replace(link, f"{chain.gold[position - 1]:.0f}")
        assert restored == bundle.prompt


def test_pairs_never_reuse_a_question_and_are_reproducible():
    pairs = build_pairs(_pool(), 8, seed=3)
    used = [i for bundle, _ in pairs for i in bundle.meta["source"]]
    assert len(used) == len(set(used))
    assert pairs == build_pairs(_pool(), 8, seed=3)


def test_wiki_helpers():
    assert article_title("https://en.wikipedia.org/wiki/James_A._Garfield") == "James A. Garfield"
    docs = passages("Kandy", "Kandy is a city.\n== History ==\nThe temple holds the tooth relic.")
    assert docs[1].startswith("Kandy (History):")
    assert bm25_top("tooth relic temple", docs, 1) == [1]
