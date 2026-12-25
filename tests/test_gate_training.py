import numpy as np

from soloist.router.gate_training import (
    build_table,
    evaluate_gate,
    fixed_results,
    group_of,
    out_of_fold,
)
from soloist.types import Task


def _runs(n=80):
    """Even questions are easy for the small model. Odd ones need the big one."""
    rng = np.random.default_rng(0)
    runs, tasks = [], {}
    for i in range(n):
        name = f"gsm8k-{i:04d}"
        tasks[name] = Task(name, "gsm8k", "What is 1 + 1?" + " more" * (i % 2) * 20, 2.0, "number")
        for model, size in (("small", 1.0), ("big", 5.0)):
            for setup, out in (("solo", 100), ("tries", 100), ("team", 400), ("critic", 200)):
                right = float(i % 2 == 0 or model == "big")
                step = {
                    "answer": 2.0 if right else 3.0,
                    "correct": right,
                    "prompt_tokens": 0,
                    "completion_tokens": out,
                }
                copies = 5 if setup == "tries" else 1
                runs.append(
                    {
                        "task": name,
                        "family": "gsm8k",
                        "model": model,
                        "params_b": size,
                        "setup": setup,
                        "correct": right,
                        "partial": right,
                        "prompt_tokens": 0,
                        "completion_tokens": out * copies,
                        "signals": {
                            "confidence": 0.9 if right else 0.5 + 0.05 * rng.random(),
                            "min_logprob": -1.0,
                            "answer_tokens": 100.0,
                            "parsed": 1.0,
                            "truncated": 0.0,
                        },
                        "trace": [step] * copies,
                    }
                )
    return runs, tasks


def test_table_charges_only_the_extra_tries():
    runs, tasks = _runs(10)
    table = build_table(runs, tasks, ["small", "big"])
    tries = table.moves.index("small/tries")
    team = table.moves.index("small/team")
    # agreement stops the vote at two tries, one of which solo already paid for
    assert np.allclose(table.extra[:, tries], 0.1)
    assert np.allclose(table.total[:, tries], 0.2)
    assert np.allclose(table.extra[:, team], 0.4)


def test_gate_beats_random_mixing_when_questions_differ():
    runs, tasks = _runs()
    table = build_table(runs, tasks, ["small", "big"])
    (row,) = evaluate_gate(table, out_of_fold(table, repeats=2), budgets=[0.4])
    assert row["accuracy"] > 0.95
    assert row["cost"] <= 0.45
    assert row["accuracy"] > row["mixing_line"] + 0.1
    assert row["share"]["big/solo"] > 0.4


def test_a_setup_missing_somewhere_is_not_offered_as_a_move():
    runs, tasks = _runs(10)
    runs = [r for r in runs if (r["task"], r["model"], r["setup"]) != ("gsm8k-0003", "big", "team")]
    table = build_table(runs, tasks, ["small", "big"])
    assert len(table.tasks) == 10
    assert "big/team" not in table.moves
    assert "big/solo" in table.moves


def test_twins_share_a_fold():
    assert group_of("bundle-0003") == group_of("chain-0003") != group_of("chain-0004")
    assert group_of("gsm8k-0003") == "gsm8k-0003"


def test_fixed_results_cover_every_setup():
    runs, tasks = _runs(6)
    assert set(fixed_results(build_table(runs, tasks, ["small", "big"]))) == {
        f"{m}/{s}" for m in ("small", "big") for s in ("solo", "tries", "team", "critic")
    }
