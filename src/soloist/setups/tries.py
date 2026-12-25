"""One agent, several attempts, then a vote.

The first attempt is the same greedy call the solo setup makes, and the rest are sampled. So
moving from solo to tries only ever adds attempts, it never throws the first one away.

This is the control that decides whether a team is worth anything. A team spends more tokens
than one agent, so it has to be compared with one agent that was given the same tokens.
"""

from __future__ import annotations

from soloist.ledger import BudgetExhausted
from soloist.llm import Session
from soloist.setups.solo import MAX_TOKENS, SAMPLE_TEMPERATURE, solver_messages, step
from soloist.stopping import never_stop
from soloist.tasks.answers import extract, majority, visible_check
from soloist.types import Outcome, Task


def run_tries(task: Task, session: Session, n: int = 3, should_stop=never_stop) -> Outcome:
    """Sample up to n answers. `should_stop(votes, runner_up, taken, n)` can end it early.

    Code cannot be voted on by comparing strings, so for coding tasks the first attempt that
    passes the test shown in the prompt wins, and sampling stops there.
    """
    answers, trace = [], []
    stop_reason = "all tries used"
    for i in range(n):
        try:
            result = session.ask(
                "solo",
                solver_messages(task),
                max_tokens=MAX_TOKENS[task.kind],
                temperature=SAMPLE_TEMPERATURE if i else 0.0,
                seed=session.seed + i,
            )
        except BudgetExhausted:
            stop_reason = "budget"
            break
        answer = extract(task.kind, result.text)
        passes = visible_check(task, answer)
        answers.append(answer)
        trace.append(step("solo", result, answer=answer, visible_check=passes))
        if passes:
            return _outcome(task, session, answers, trace, len(answers) - 1, "passed visible test")
        if task.kind != "code":
            _, votes, runner_up = majority(task.kind, answers)
            if should_stop(votes, runner_up, len(answers), n):
                stop_reason = "tries agree"
                break
    winner, votes, _ = majority(task.kind, answers)
    if task.kind == "code":
        winner = next((i for i, a in enumerate(answers) if a is not None), None)
    outcome = _outcome(task, session, answers, trace, winner, stop_reason)
    outcome.signals["agreement"] = votes / len(answers) if answers else 0.0
    return outcome


def _outcome(task, session, answers, trace, winner, reason) -> Outcome:
    return Outcome(
        answer=answers[winner] if winner is not None else None,
        text=trace[winner]["text"] if winner is not None else "",
        setup="tries",
        calls=session.ledger.calls,
        stop_reason=reason,
        signals={"tries": float(len(answers))},
        trace=trace,
    )
