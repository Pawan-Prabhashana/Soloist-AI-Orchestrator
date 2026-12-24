"""Matched pairs that isolate task structure.

A `bundle` asks k independent GSM8K questions at once. A `chain` asks the same k questions,
except that one number in each later question is replaced by "the answer to Question i".
Every pair has the same questions, the same arithmetic and the same gold answers. Only the
dependency differs, so any change in how well a team does is caused by the structure.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Sequence

from soloist.types import Task

_INTEGER = re.compile(r"(?<![\d.,/$%])\d{1,4}(?![\d,%/]|\.\d)")


def _link_table(questions: Sequence[tuple[str, float]]) -> dict[int, list[tuple[int, int, int]]]:
    """Map a value to the questions that mention it exactly once: (index, start, end)."""
    table: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for i, (text, _) in enumerate(questions):
        spans: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for m in _INTEGER.finditer(text):
            spans[int(m.group())].append(m.span())
        for value, where in spans.items():
            if value >= 2 and len(where) == 1:
                table[value].append((i, *where[0]))
    return table


def _build_chain(questions, table, length: int, rng: random.Random, used: set[int]):
    start = rng.randrange(len(questions))
    if start in used:
        return None
    steps = [(start, None)]
    while len(steps) < length:
        value = questions[steps[-1][0]][1]
        if value != int(value):
            return None
        taken = used | {i for i, _ in steps}
        options = [o for o in table.get(int(value), []) if o[0] not in taken]
        if not options:
            return None
        i, lo, hi = rng.choice(options)
        steps.append((i, (lo, hi)))
    return steps


def _prompt(parts: Sequence[str]) -> str:
    body = "\n\n".join(f"Question {i}: {p}" for i, p in enumerate(parts, 1))
    return f"Answer all {len(parts)} questions.\n\n{body}"


def build_pairs(
    questions: Sequence[tuple[str, float]],
    n: int,
    lengths: Sequence[int] = (2, 3, 4),
    seed: int = 0,
) -> list[tuple[Task, Task]]:
    """Return n (bundle, chain) pairs, cycling through the lengths. No question is reused."""
    rng = random.Random(seed)
    table = _link_table(questions)
    used: set[int] = set()
    pairs: list[tuple[Task, Task]] = []
    for _ in range(200_000):
        if len(pairs) == n:
            return pairs
        length = lengths[len(pairs) % len(lengths)]
        steps = _build_chain(questions, table, length, rng, used)
        if steps is None:
            continue
        used.update(i for i, _ in steps)
        plain = [questions[i][0] for i, _ in steps]
        linked = [plain[0]]
        for position, (i, span) in enumerate(steps[1:], 1):
            text, (lo, hi) = questions[i][0], span
            linked.append(f"{text[:lo]}[the answer to Question {position}]{text[hi:]}")
        gold = tuple(questions[i][1] for i, _ in steps)
        number = len(pairs)
        meta = {"length": length, "pair": number, "source": [i for i, _ in steps]}
        pairs.append(
            (
                Task(f"bundle-{number:04d}", "bundle", _prompt(plain), gold, "numbers", meta),
                Task(f"chain-{number:04d}", "chain", _prompt(linked), gold, "numbers", meta),
            )
        )
    raise ValueError(f"only {len(pairs)} of {n} pairs could be built from this pool")
