"""What the gate looks at: the question itself, then how the first attempt went."""

from __future__ import annotations

import re

import numpy as np

from soloist.types import Task

_BACK_REFERENCE = re.compile(
    r"\b(?:the answer to question|the (?:answer|result) (?:to|of|from) (?:question|step|part)|"
    r"your (?:previous|earlier) answer|the previous (?:answer|result|step))\b",
    re.IGNORECASE,
)
_QUESTION_HEAD = re.compile(r"^\s*(?:question|part|task|\(?[a-z0-9]\))\s*\d*\s*[:.)]", re.I | re.M)

QUESTION_FEATURES = (
    "log_words",
    "log_context_words",
    "asks",
    "links",
    "numbers",
    "is_code",
    "is_list",
    "is_span",
)
SIGNAL_FEATURES = ("confidence", "log_min_prob", "log_answer_tokens", "parsed", "truncated")


def question_features(task: Task) -> np.ndarray:
    text = task.prompt
    heads = len(_QUESTION_HEAD.findall(text))
    return np.array(
        [
            np.log1p(len(text.split())),
            np.log1p(len(task.meta.get("context", "").split())),
            max(heads, 1),
            len(_BACK_REFERENCE.findall(text)),
            np.log1p(len(re.findall(r"\d+(?:\.\d+)?", text))),
            task.kind == "code",
            task.kind == "numbers",
            task.kind == "span",
        ],
        dtype=float,
    )


def signal_features(signals: dict[str, float | None]) -> np.ndarray:
    def read(name: str, default: float) -> float:
        value = signals.get(name)
        return default if value is None or value != value else float(value)

    return np.array(
        [
            read("confidence", 0.85),
            max(read("min_logprob", -3.0), -15.0),
            np.log1p(read("answer_tokens", 150.0)),
            read("parsed", 1.0),
            read("truncated", 0.0),
        ]
    )
