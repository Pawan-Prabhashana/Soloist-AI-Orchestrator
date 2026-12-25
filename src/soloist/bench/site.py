"""Exports the benchmark for the results page in docs/.

The files are plain scripts rather than JSON, so the page also works when opened from disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from soloist.bench.report import FAMILY_NAMES, gate_table, model_order
from soloist.router.gate_training import fixed_results, out_of_fold


def _round(values, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def score_data(tasks, runs, summary: dict[str, Any]) -> dict[str, Any]:
    """Per question: what the gate predicted without having seen it, and what happened."""
    table = gate_table(tasks, runs)
    predictions = out_of_fold(table)
    chance = np.mean([c for c, _ in predictions], 0)
    extra = np.mean([e for _, e in predictions], 0)
    return {
        "models": model_order(runs),
        "moves": table.moves,
        "families": {f: FAMILY_NAMES[f] for f in FAMILY_NAMES if f in set(table.families)},
        "fixed": {
            k: {"accuracy": round(r.accuracy, 4), "cost": round(r.cost, 4)}
            for k, r in fixed_results(table).items()
        },
        "oracle": summary["gate"]["oracle"],
        "runs": summary["runs"],
        "tokens": summary["tokens"],
        "questions": [
            {
                "id": name,
                "family": tasks[name].family,
                "prompt": tasks[name].prompt,
                "gold": tasks[name].gold,
                "chance": _round(chance[i]),
                "extra": _round(extra[i]),
                "correct": [int(c) for c in table.correct[i]],
                "cost": _round(table.total[i]),
            }
            for i, name in enumerate(table.tasks)
        ],
    }


def trace_data(runs, keep: set[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for run in runs:
        if run["task"] not in keep:
            continue
        out.setdefault(run["task"], {})[f"{run['model']}/{run['setup']}"] = {
            "correct": int(run["correct"]),
            "steps": [
                [s["role"], s["prompt_tokens"], s["completion_tokens"], s["text"]]
                for s in run["trace"]
            ],
        }
    return out


def write_site(tasks, runs, summary: dict[str, Any], folder: Path = Path("docs/data")) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    score = score_data(tasks, runs, summary)
    traces = trace_data(runs, {q["id"] for q in score["questions"]})
    for name, key, body in (("score", "SCORE", score), ("traces", "TRACES", traces)):
        text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        # "</" would end the script element if the file were ever inlined
        text = text.replace("</", "<\\/")
        (folder / f"{name}.js").write_text(f"window.{key}={text};\n", encoding="utf-8")
