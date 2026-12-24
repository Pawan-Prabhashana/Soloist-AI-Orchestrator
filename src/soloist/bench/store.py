"""The published benchmark: questions in one file, runs in another."""

from __future__ import annotations

import gzip
import io
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from soloist.bench.grid import read_runs
from soloist.types import Task

FOLDER = Path("results/grid")


def _open(path: Path, mode: str):
    if path.suffix != ".gz":
        return path.open(mode, encoding="utf-8")
    if "r" in mode:
        return gzip.open(path, "rt", encoding="utf-8")
    # a fixed timestamp keeps the file identical when its content is
    raw = gzip.GzipFile(path, "wb", compresslevel=9, mtime=0)
    return io.TextIOWrapper(raw, encoding="utf-8", newline="\n")


def write_lines(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "w") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def save(tasks: Iterable[Task], runs: Iterable[dict[str, Any]], folder: Path = FOLDER) -> None:
    runs = sorted(runs, key=lambda r: (r["model"], r["setup"], r["task"]))
    used = {r["task"] for r in runs}
    rows = (asdict(t) for t in sorted(tasks, key=lambda t: t.id) if t.id in used)
    write_lines(folder / "questions.jsonl.gz", rows)
    write_lines(folder / "runs.jsonl.gz", runs)


def load(folder: Path = FOLDER) -> tuple[dict[str, Task], list[dict[str, Any]]]:
    tasks = {}
    for row in read_runs(folder / "questions.jsonl.gz"):
        gold = row["gold"]
        tasks[row["id"]] = Task(**{**row, "gold": tuple(gold) if isinstance(gold, list) else gold})
    return tasks, list(read_runs(folder / "runs.jsonl.gz"))
