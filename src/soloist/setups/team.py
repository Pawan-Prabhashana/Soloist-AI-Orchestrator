"""A planner splits the task, workers solve the parts in parallel, and the planner combines them.

Workers see only their own part, plus any passages the task came with. That is what makes the
work parallel, and it is also why a team struggles when one part needs another part's answer.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from soloist.ledger import BudgetExhausted
from soloist.llm import Messages, Session
from soloist.setups.solo import MAX_TOKENS, step
from soloist.tasks.answers import answer_format, extract
from soloist.types import Outcome, Task

MAX_WORKERS = 4

PLANNER = (
    "You lead a team of up to {limit} workers. Split the task into parts that can be worked on at "
    "the same time. Do not solve anything yourself. Workers cannot see the task or each other, so "
    "copy every fact a part needs into that part. Use as few parts as possible, and if the task "
    "cannot be split, give one part containing the whole task.\n"
    "Reply with only a JSON list of strings."
)
# the example copies every fact into its part: planners that shorten the parts lose the task
_PENS = "A shop sells pens at $2 and pads at $3. Nimal buys 4 pens and 2 pads. What does he pay?"
_TANK = "A tank holds 90 litres and leaks 6 litres an hour. How many hours until it is empty?"
EXAMPLE_TASK = f"Task:\nAnswer both questions.\n\nQuestion 1: {_PENS}\n\nQuestion 2: {_TANK}"
EXAMPLE_PLAN = json.dumps([_PENS, _TANK])
WORKER = (
    "You are one worker on a team. Solve only the part you are given. Always write your working "
    "first, one short line per step, then state the result."
)
COMBINER = (
    "You lead a team. Use your workers' reports to give the final answer to the task. "
    "Fix anything that is missing or does not fit together."
)


def parse_plan(text: str, limit: int = MAX_WORKERS) -> list[str]:
    """Read the planner's parts. Small models often miss the JSON format, so be forgiving."""
    match = None
    for pattern in (r"\[.*\]", r"\{.*\}"):
        match = re.search(pattern, text, re.DOTALL) or match
        if not match:
            continue
        try:
            parts = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if isinstance(parts, dict):
            parts = list(parts.values())
        if isinstance(parts, list):
            clean = [_as_text(p) for p in parts]
            return [p for p in clean if p][:limit]
    quoted = [q.strip() for q in re.findall(r'"((?:[^"\\]|\\.)*)"', text)]
    if match and any(len(q.split()) > 3 for q in quoted):
        return [q for q in quoted if len(q.split()) > 3][:limit]
    lines = re.findall(r"^\s*(?:\d+[.)]|[-*])\s+(.+)$", text, re.MULTILINE)
    return [line.strip() for line in lines if line.strip()][:limit]


def _as_text(part) -> str:
    if isinstance(part, dict):
        return " ".join(str(v) for v in part.values()).strip()
    return str(part).strip()


def _with_passages(task: Task, text: str) -> str:
    context = task.meta.get("context")
    return f"Passages:\n{context}\n\n{text}" if context else text


def run_team(task: Task, session: Session) -> Outcome:
    trace: list[dict] = []
    reports: list[str] = []
    try:
        plan = session.ask("planner", _plan_messages(task), max_tokens=700)
        parts = parse_plan(plan.text)
        fell_back = not parts
        if fell_back:
            parts = [task.prompt]
        trace.append(step("planner", plan, parts=parts, fell_back=fell_back))

        def work(part: str):
            messages = [
                {"role": "system", "content": WORKER},
                {"role": "user", "content": _with_passages(task, part)},
            ]
            return session.ask("worker", messages, max_tokens=MAX_TOKENS["number"])

        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            for future in [pool.submit(work, p) for p in parts]:
                result = future.result()
                trace.append(step("worker", result))
                reports.append(result.text)

        final = session.ask(
            "combiner", _combine_messages(task, parts, reports), max_tokens=MAX_TOKENS[task.kind]
        )
    except BudgetExhausted:
        last = reports[-1] if reports else ""
        answer = extract(task.kind, last) if last else None
        return Outcome(answer, last, "team", session.ledger.calls, "budget", {}, trace)

    answer = extract(task.kind, final.text)
    trace.append(step("combiner", final, answer=answer))
    signals = {"parts": float(len(parts)), "plan_failed": float(fell_back)}
    return Outcome(answer, final.text, "team", session.ledger.calls, "done", signals, trace)


def _plan_messages(task: Task) -> Messages:
    return [
        {"role": "system", "content": PLANNER.format(limit=MAX_WORKERS)},
        {"role": "user", "content": EXAMPLE_TASK},
        {"role": "assistant", "content": EXAMPLE_PLAN},
        {"role": "user", "content": f"Task:\n{_with_passages(task, task.prompt)}"},
    ]


def _combine_messages(task: Task, parts: list[str], reports: list[str]) -> Messages:
    body = "\n\n".join(
        f"Part {i}: {part}\nReport {i}: {report}"
        for i, (part, report) in enumerate(zip(parts, reports), 1)
    )
    return [
        {"role": "system", "content": COMBINER},
        {"role": "user", "content": f"Task:\n{task.prompt}\n\n{body}\n\n{answer_format(task)}"},
    ]
