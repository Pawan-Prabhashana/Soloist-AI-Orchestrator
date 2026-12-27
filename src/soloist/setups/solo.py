"""One agent, one attempt. The setup every other one has to beat."""

from __future__ import annotations

import math
from typing import Any

from soloist.ledger import BudgetExhausted
from soloist.llm import Messages, Session
from soloist.tasks.answers import extract
from soloist.tasks.registry import question_text
from soloist.types import Completion, Outcome, Task

# without the example, some models list the steps, never do the sums, and guess the answer
WORKING = (
    "Always write your working first, one short line per step, and write out every calculation in "
    "full with its result, like 3 * 4 = 12."
)
SYSTEM = (
    f"You are a careful problem solver. {WORKING} Give the final answer only after the working."
)
CODER = "You are a careful Python programmer. Reply with only the code, no explanation."
SAMPLE_TEMPERATURE = 0.7
MAX_TOKENS = {"number": 600, "numbers": 1200, "span": 250, "code": 400}


def solver_messages(task: Task) -> Messages:
    return [
        {"role": "system", "content": CODER if task.kind == "code" else SYSTEM},
        {"role": "user", "content": question_text(task)},
    ]


def step(role: str, result: Completion, **extra: Any) -> dict[str, Any]:
    """One line of the trace saved with every run."""
    return {
        "role": role,
        "text": result.text,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "finish_reason": result.finish_reason,
        "mean_logprob": result.mean_logprob,
        "min_logprob": result.min_logprob,
        **extra,
    }


def confidence_signals(result: Completion, answer: Any) -> dict[str, float]:
    """Cheap evidence about an attempt, available without spending another token."""
    mean = result.mean_logprob
    return {
        "parsed": float(answer is not None),
        "truncated": float(result.finish_reason == "length"),
        "confidence": math.exp(mean) if mean is not None else float("nan"),
        "min_logprob": result.min_logprob if result.min_logprob is not None else float("nan"),
        "answer_tokens": float(result.completion_tokens),
    }


def run_solo(task: Task, session: Session) -> Outcome:
    try:
        result = session.ask(
            "solo", solver_messages(task), max_tokens=MAX_TOKENS[task.kind], temperature=0.0
        )
    except BudgetExhausted:
        return Outcome(None, "", "solo", session.ledger.calls, "budget")
    answer = extract(task.kind, result.text)
    return Outcome(
        answer=answer,
        text=result.text,
        setup="solo",
        calls=session.ledger.calls,
        signals=confidence_signals(result, answer),
        trace=[step("solo", result, answer=answer)],
    )
