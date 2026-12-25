"""A worker answers, a critic reviews, and the worker revises if the critic objects."""

from __future__ import annotations

from soloist.ledger import BudgetExhausted
from soloist.llm import Session
from soloist.setups.solo import MAX_TOKENS, confidence_signals, solver_messages, step
from soloist.tasks.answers import answer_format, extract, visible_check
from soloist.tasks.registry import question_text
from soloist.types import Outcome, Task

CRITIC = (
    "You review another agent's solution. Check each step against the task. If it is right, "
    "reply with only the word APPROVE. If not, reply with REVISE and say briefly what is wrong."
)


def approves(review: str) -> bool:
    text = review.upper()
    return "APPROVE" in text and "REVISE" not in text


def run_critic(task: Task, session: Session, rounds: int = 1) -> Outcome:
    trace: list[dict] = []
    answer, text, signals = None, "", {}
    try:
        draft = session.ask("worker", solver_messages(task), max_tokens=MAX_TOKENS[task.kind])
        text = draft.text
        answer = extract(task.kind, text)
        signals = confidence_signals(draft, answer)
        trace.append(step("worker", draft, answer=answer))
        for _ in range(rounds):
            passes = visible_check(task, answer)
            note = (
                "" if passes is None else f"\n\nThe shown test {'passes' if passes else 'fails'}."
            )
            review = session.ask(
                "critic",
                [
                    {"role": "system", "content": CRITIC},
                    {
                        "role": "user",
                        "content": f"Task:\n{question_text(task)}\n\nSolution:\n{text}{note}",
                    },
                ],
                max_tokens=250,
            )
            approved = approves(review.text)
            trace.append(step("critic", review, approved=approved, visible_check=passes))
            signals["approved"] = float(approved)
            if approved:
                return Outcome(
                    answer, text, "critic", session.ledger.calls, "approved", signals, trace
                )
            revision = session.ask(
                "worker",
                [
                    *solver_messages(task),
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": f"A reviewer said:\n{review.text}{note}\n\n"
                        f"Give your corrected solution. {answer_format(task)}",
                    },
                ],
                max_tokens=MAX_TOKENS[task.kind],
            )
            revised = extract(task.kind, revision.text)
            trace.append(step("worker", revision, answer=revised))
            if revised is not None:
                answer, text = revised, revision.text
    except BudgetExhausted:
        return Outcome(answer, text, "critic", session.ledger.calls, "budget", signals, trace)
    return Outcome(answer, text, "critic", session.ledger.calls, "revised", signals, trace)
