"""Pulling an answer out of model text and marking it."""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Hashable, Sequence
from typing import Any

from soloist.tasks.sandbox import run_python
from soloist.types import Task

_NUMBER = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")
_FINAL = re.compile(r"answers?\s*(?:is|are)?\s*[:=]\s*(.+)", re.IGNORECASE)
_LABELLED = re.compile(r"answer\s*(?:to\s+question\s*)?(\d+)\s*[:=]\s*(.+)", re.IGNORECASE)
_PART = re.compile(r"^\s*Question \d+\s*:", re.MULTILINE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", re.DOTALL)

FORMATS = {
    "number": "Show your working, then finish with one line in the form 'Answer: <number>'.",
    "span": "Explain briefly which passages you used, then finish with one line in the form "
    "'Answer: <answer>', using as few words as possible.",
    "code": "Reply with the complete function in a single ```python code block.",
}


def answer_format(task: Task) -> str:
    """How the final answer has to be written.

    Several questions at once get one labelled line each. Asked for a single combined line,
    small models tend to write it right after the first question and stop there.
    """
    if task.kind != "numbers":
        return FORMATS[task.kind]
    count = max(len(_PART.findall(task.prompt)), 1)
    lines = "\n".join(f"Answer {i}: <number>" for i in range(1, count + 1))
    return (
        f"Show your working for all {count} questions first. "
        f"Then end your reply with these {count} lines, filled in:\n{lines}"
    )


def to_number(text: str) -> float | None:
    found = _NUMBER.findall(text)
    if not found:
        return None
    return _as_float(found[-1])


def _as_float(token: str) -> float | None:
    try:
        return float(token.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def _final_line(text: str) -> str | None:
    clean = text.replace("**", "").replace("`", "")
    lines = _FINAL.findall(clean)
    if lines:
        return lines[-1].strip()
    boxed = _BOXED.findall(clean)
    return boxed[-1].strip() if boxed else None


def extract(kind: str, text: str) -> Any:
    """Return the parsed answer, or None when the text does not contain one."""
    if kind == "code":
        blocks = _CODE.findall(text)
        code = blocks[-1] if blocks else (text if "def " in text else "")
        return code.strip() or None
    if kind == "numbers":
        labelled = {int(i): v for i, v in _LABELLED.findall(text.replace("**", ""))}
        if labelled and max(labelled) <= 20:
            # a missing line stays a gap, so the other parts keep their place
            wanted = range(1, max(labelled) + 1)
            return tuple(to_number(labelled[i]) if i in labelled else None for i in wanted)
    final = _final_line(text)
    if kind == "number":
        value = to_number(final) if final else None
        return value if value is not None else to_number(text)
    if kind == "numbers":
        if final is None:
            return None
        # "3, 1,200" and "3,1200" both have to survive, so split on comma-space first
        parts = [p for p in re.split(r",\s+|;\s*|\s+and\s+", final) if p.strip()]
        if len(parts) == 1 and re.fullmatch(r"[-$\d.]+(?:,[-$\d.]+)+", parts[0].strip()):
            parts = parts[0].split(",")
        values = [to_number(p) for p in parts]
        return tuple(values) if values and all(v is not None for v in values) else None
    if kind == "span":
        return final.strip(" .\"'") if final else None
    raise ValueError(f"unknown answer kind: {kind}")


def normalise_span(text: str) -> str:
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(w for w in text.split() if w not in {"a", "an", "the"})


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-4 * max(1.0, abs(b))


def grade(task: Task, answer: Any) -> float:
    """1.0 for a correct answer, 0.0 otherwise. Lists must be right in every position."""
    if answer is None:
        return 0.0
    if task.kind == "number":
        return float(_close(answer, float(task.gold)))
    if task.kind == "numbers":
        same_length = len(answer) == len(task.gold)
        return float(same_length and all(_close(a, g) for a, g in zip(answer, task.gold)))
    if task.kind == "span":
        given = normalise_span(answer)
        golds = [normalise_span(g) for g in (task.gold, *task.meta.get("aliases", ()))]
        return float(any(_span_match(given, g) for g in golds if g))
    if task.kind == "code":
        return float(run_python(answer, task.meta["tests"], task.meta.get("imports", ())).passed)
    raise ValueError(f"unknown answer kind: {task.kind}")


def _span_match(given: str, gold: str) -> bool:
    if given == gold:
        return True
    padded = f" {given} "
    return f" {gold} " in padded and len(given.split()) <= len(gold.split()) + 4


def partial_credit(task: Task, answer: Any) -> float:
    """Share of list positions that are right. Same as grade for single answers."""
    if task.kind != "numbers" or answer is None:
        return grade(task, answer)
    hits = sum(_close(a, g) for a, g in zip(answer, task.gold))
    return hits / len(task.gold)


def visible_check(task: Task, answer: Any) -> bool | None:
    """Run the one example test the prompt already shows. None when a task has no such check."""
    if task.kind != "code" or not task.meta.get("visible_tests"):
        return None
    if answer is None:
        return False
    return run_python(answer, task.meta["visible_tests"], task.meta.get("imports", ())).passed


def vote_key(kind: str, answer: Any) -> Hashable | None:
    if answer is None:
        return None
    if kind == "number":
        return round(answer, 4)
    if kind == "numbers":
        return tuple(None if v is None else round(v, 4) for v in answer)
    if kind == "span":
        return normalise_span(answer)
    return " ".join(answer.split())


def majority(kind: str, answers: Sequence[Any]) -> tuple[int | None, int, int]:
    """Index of the first answer in the largest group, its votes, and the runner-up's votes.

    Unparseable answers do not vote. Ties go to the group that appeared first.
    """
    keys = [vote_key(kind, a) for a in answers]
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return None, 0, 0
    order = {k: keys.index(k) for k in counts}
    ranked = sorted(counts, key=lambda k: (-counts[k], order[k]))
    runner_up = counts[ranked[1]] if len(ranked) > 1 else 0
    return order[ranked[0]], counts[ranked[0]], runner_up
