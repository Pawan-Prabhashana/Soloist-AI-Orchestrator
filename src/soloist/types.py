from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Task:
    """One question plus everything a grader needs to mark it."""

    id: str
    family: str
    prompt: str
    gold: Any
    kind: str = "number"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float = 0.0
    finish_reason: str = "stop"
    mean_logprob: float | None = None
    min_logprob: float | None = None
    cached: bool = False


@dataclass(frozen=True)
class Call:
    """A single model call as it appears in the ledger."""

    role: str
    model: str
    params_b: float
    prompt_tokens: int
    completion_tokens: int
    seconds: float = 0.0


@dataclass
class Outcome:
    """What a setup returns: an answer, the calls that paid for it, and why it stopped."""

    answer: Any
    text: str
    setup: str
    calls: list[Call]
    stop_reason: str = "done"
    signals: dict[str, float] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens
