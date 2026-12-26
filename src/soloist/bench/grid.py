"""Runs every question through every setup and saves one JSON line per run."""

from __future__ import annotations

import gzip
import json
import math
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from soloist.ledger import Ledger
from soloist.llm import ChatModel, Session
from soloist.setups import SETUPS
from soloist.tasks.answers import grade, partial_credit
from soloist.types import Outcome, Task


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def record(task: Task, model: ChatModel, setup: str, seed: int, out: Outcome) -> dict[str, Any]:
    trace = out.trace
    if setup == "tries":
        trace = [
            {
                **s,
                "correct": grade(task, s["answer"]),
                "partial": partial_credit(task, s["answer"]),
            }
            for s in trace
        ]
    return _clean(
        {
            "task": task.id,
            "family": task.family,
            "model": model.name,
            "params_b": model.params_b,
            "setup": setup,
            "seed": seed,
            "correct": grade(task, out.answer),
            "partial": partial_credit(task, out.answer),
            "answer": out.answer,
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "calls": len(out.calls),
            "seconds": round(sum(c.seconds for c in out.calls), 3),
            "stop_reason": out.stop_reason,
            "signals": out.signals,
            "trace": trace,
        }
    )


def run_one(task: Task, model: ChatModel, setup: str, seed: int, **options: Any) -> dict[str, Any]:
    session = Session(model, Ledger(), seed=seed)
    return record(task, model, setup, seed, SETUPS[setup](task, session, **options))


def read_runs(path: str | Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def drop_unfinished_line(path: Path) -> None:
    """Remove a half-written last line, left behind when a run was killed mid-write."""
    with path.open("rb+") as file:
        body = file.read()
        if body and not body.endswith(b"\n"):
            file.truncate(body.rfind(b"\n") + 1)


def run_grid(
    tasks: Iterable[Task],
    model: ChatModel,
    setups: Iterable[str],
    out: str | Path,
    *,
    tries: int = 3,
    seed: int = 0,
    workers: int = 4,
    log=lambda line: print(line, file=sys.stderr, flush=True),
) -> int:
    """Append missing runs to `out`. Finished runs are skipped, so it can be restarted."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        drop_unfinished_line(out)
        done = {(r["task"], r["model"], r["setup"]) for r in read_runs(out)}
    # setup by setup, so the attempt that solo, tries and critic share is generated once
    tasks = list(tasks)
    jobs = [
        (task, setup)
        for setup in setups
        for task in tasks
        if (task.id, model.name, setup) not in done
    ]
    log(f"{model.name}: {len(jobs)} runs to do, {len(done)} already saved in {out.name}")
    started = time.perf_counter()
    finished = 0
    with ThreadPoolExecutor(workers) as pool, out.open("a", encoding="utf-8") as sink:
        futures = {
            pool.submit(
                run_one, task, model, setup, seed, **({"n": tries} if setup == "tries" else {})
            ): (task.id, setup)
            for task, setup in jobs
        }
        for future in as_completed(futures):
            row = future.result()
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            finished += 1
            if finished % 25 == 0 or finished == len(jobs):
                minutes = (time.perf_counter() - started) / 60
                log(f"  {finished}/{len(jobs)} runs, {minutes:.1f} min")
    return finished
