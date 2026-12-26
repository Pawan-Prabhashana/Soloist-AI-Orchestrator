from soloist.bench.grid import read_runs, run_grid
from soloist.llm import ScriptedChat
from soloist.types import Task

TASKS = [Task(f"t{i}", "gsm8k", f"What is {i} + 0?", float(i), "number") for i in range(3)]


def _echo(messages):
    digits = [w for w in messages[-1]["content"].split() if w.isdigit()]
    return f"Answer: {digits[0]}" if digits else "APPROVE"


def test_grid_saves_one_line_per_run_and_resumes(tmp_path):
    out = tmp_path / "runs.jsonl"
    quiet = {"log": lambda line: None, "workers": 2}
    assert run_grid(TASKS[:2], ScriptedChat(_echo), ["solo", "tries"], out, tries=3, **quiet) == 4
    again = ScriptedChat(_echo)
    assert run_grid(TASKS, again, ["solo", "tries"], out, tries=3, **quiet) == 2
    assert len(again.seen) == 4

    rows = list(read_runs(out))
    assert len({(r["task"], r["setup"]) for r in rows}) == 6
    assert all(r["correct"] == 1 for r in rows)


def test_each_try_is_graded_so_smaller_budgets_can_be_replayed(tmp_path):
    out = tmp_path / "runs.jsonl"
    run_grid(
        TASKS[1:2],
        ScriptedChat(["Answer: 9", "Answer: 1", "Answer: 1"]),
        ["tries"],
        out,
        tries=3,
        workers=1,
        log=lambda line: None,
    )
    (row,) = read_runs(out)
    assert [s["correct"] for s in row["trace"]] == [0, 1, 1]
    assert row["correct"] == 1


def test_a_line_cut_off_by_a_kill_is_run_again(tmp_path):
    out = tmp_path / "runs.jsonl"
    quiet = {"log": lambda line: None, "workers": 1}
    run_grid(TASKS, ScriptedChat(_echo), ["solo"], out, **quiet)
    whole = out.read_text(encoding="utf-8")
    out.write_text(whole[:-40], encoding="utf-8")
    assert run_grid(TASKS, ScriptedChat(_echo), ["solo"], out, **quiet) == 1
    assert len(list(read_runs(out))) == 3
