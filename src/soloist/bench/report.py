"""Builds every published number from the saved runs.

Nothing in the README tables is typed by hand: they are written between marker comments, and
`soloist report` regenerates them together with results/summary.json and the charts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soloist.bench import store
from soloist.bench.analysis import (
    bootstrap,
    index_runs,
    matched_table,
    replay_tries,
    setup_table,
    structure_effect,
)
from soloist.router.gate import Gate
from soloist.router.gate_training import (
    GateTable,
    build_table,
    columns,
    evaluate_gate,
    fixed_results,
    group_of,
    out_of_fold,
)
from soloist.router.policy import oracle, price_for_budget
from soloist.stopping import lead_of

FAMILY_NAMES = {
    "bundle": "Bundle (independent parts)",
    "chain": "Chain (each part needs the last)",
    "gsm8k": "GSM8K (one maths question)",
    "mbpp": "MBPP (coding)",
    "musique": "MuSiQue (multi-hop reading)",
    "frames": "FRAMES (multi-article reading)",
}
SETUP_NAMES = {
    "solo": "One agent",
    "tries": "One agent, several tries",
    "team": "Planner and workers",
    "critic": "Worker and critic",
}
GATE_BUDGETS = 7


def model_order(runs: list[dict[str, Any]]) -> list[str]:
    sizes = {r["model"]: r["params_b"] for r in runs}
    return sorted(sizes, key=sizes.get)


def gate_table(tasks, runs) -> GateTable:
    return build_table(runs, tasks, model_order(runs))


def matched_summary(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Team minus one agent at equal compute, with the interval over question groups."""
    rows = []
    families = [f for f in FAMILY_NAMES if f in set(table["family"])]
    for model in table["model"].unique():
        for setup in table["setup"].unique():
            part = table[(table["model"] == model) & (table["setup"] == setup)]
            for family in [*families, "all"]:
                some = part if family == "all" else part[part["family"] == family]
                if some.empty:
                    continue
                gain = (some["correct"] - some["matched_correct"]).to_numpy()
                partial = (some["partial"] - some["matched_partial"]).to_numpy()
                groups = some["task"].map(group_of).to_numpy()
                mean, low, high = bootstrap(gain, groups)
                p_mean, p_low, p_high = bootstrap(partial, groups)
                rows.append(
                    {
                        "model": model,
                        "setup": setup,
                        "family": family,
                        "n": len(some),
                        "accuracy": some["correct"].mean(),
                        "matched_accuracy": some["matched_correct"].mean(),
                        "solo_accuracy": some["solo_correct"].mean(),
                        "difference": mean,
                        "low": low,
                        "high": high,
                        "partial": some["partial"].mean(),
                        "matched_partial": some["matched_partial"].mean(),
                        "partial_difference": p_mean,
                        "partial_low": p_low,
                        "partial_high": p_high,
                        "cost": some["cost"].mean(),
                        "matched_cost": some["matched_cost"].mean(),
                        "matched_tries": some["matched_tries"].mean(),
                    }
                )
    return rows


def stopping_summary(runs) -> list[dict[str, Any]]:
    """What agreement-based stopping saves compared with always taking every try."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for (_, model), setups in index_runs(runs).items():
        if "tries" in setups:
            by_model.setdefault(model, []).append(setups["tries"])
    rows = []
    for model, tries in by_model.items():
        full = [replay_tries(r) for r in tries]
        early = [replay_tries(r, stop=lead_of(2)) for r in tries]
        rows.append(
            {
                "model": model,
                "tries_full": float(np.mean([r.tries for r in full])),
                "tries_early": float(np.mean([r.tries for r in early])),
                "accuracy_full": float(np.mean([r.correct for r in full])),
                "accuracy_early": float(np.mean([r.correct for r in early])),
                "saved": 1 - sum(r.cost for r in early) / sum(r.cost for r in full),
            }
        )
    return rows


def input_weight_check(runs) -> list[dict[str, Any]]:
    """Does the team verdict depend on how prompt tokens are priced?"""
    rows = []
    for weight in (0.0, 0.25, 1.0):
        table = matched_table(runs, weight)
        team = table[table["setup"] == "team"]
        for model, part in team.groupby("model"):
            gain = (part["correct"] - part["matched_correct"]).to_numpy()
            mean, low, high = bootstrap(gain, part["task"].map(group_of).to_numpy())
            rows.append(
                {
                    "input_weight": weight,
                    "model": model,
                    "difference": mean,
                    "low": low,
                    "high": high,
                }
            )
    return rows


def plan_quality(runs) -> list[dict[str, Any]]:
    """How the planner behaved: parts per plan, and plans that could not be read."""
    rows = []
    frame = pd.DataFrame(
        [
            {
                "model": r["model"],
                "family": r["family"],
                "parts": r["signals"].get("parts"),
                "failed": r["signals"].get("plan_failed"),
                "overhead": (r["prompt_tokens"] + r["completion_tokens"]),
            }
            for r in runs
            if r["setup"] == "team" and r["signals"]
        ]
    )
    for (model, family), part in frame.groupby(["model", "family"], sort=False):
        rows.append(
            {
                "model": model,
                "family": family,
                "parts": part["parts"].mean(),
                "unreadable": part["failed"].mean(),
                "one_part": (part["parts"] == 1).mean(),
            }
        )
    return rows


def gate_summary(table: GateTable) -> dict[str, Any]:
    fixed = fixed_results(table)
    low = float(table.total[:, 0].mean())
    high = max(r.cost for r in fixed.values())
    budgets = np.geomspace(low * 1.1, high, GATE_BUDGETS)
    variants = {
        "full": None,
        "question only": columns(
            ("confidence", "log_min_prob", "log_answer_tokens", "parsed", "truncated")
        ),
        "no link count": columns(("links",)),
    }
    curves = {
        name: evaluate_gate(table, out_of_fold(table, keep=keep), budgets)
        for name, keep in variants.items()
    }
    best = oracle(table.correct, table.total)
    rows = np.arange(len(best))
    return {
        "questions": len(table.tasks),
        "moves": table.moves,
        "fixed": {k: {"accuracy": r.accuracy, "cost": r.cost} for k, r in fixed.items()},
        "oracle": {
            "accuracy": float(table.correct[rows, best].mean()),
            "cost": float(table.total[rows, best].mean()),
            "share": dict(
                zip(
                    table.moves,
                    (np.bincount(best, minlength=len(table.moves)) / len(best)).round(4).tolist(),
                )
            ),
        },
        "curves": curves,
    }


def summarise(results: Path) -> dict[str, Any]:
    tasks, runs = store.load(results / "grid")
    models = model_order(runs)
    matched = matched_table(runs)
    summary: dict[str, Any] = {
        "models": models,
        "questions": len({r["task"] for r in runs}),
        "runs": len(runs),
        "tokens": int(sum(r["prompt_tokens"] + r["completion_tokens"] for r in runs)),
        "setups": setup_table(runs).replace({np.nan: None}).to_dict("records"),
        "matched": matched_summary(matched),
        "structure": [
            {"model": m, "setup": s, "metric": metric, **structure_effect(matched, m, s, metric)}
            for m in models
            for s in matched[matched["model"] == m]["setup"].unique()
            for metric in ("correct", "partial")
        ],
        "stopping": stopping_summary(runs),
        "input_weight": input_weight_check(runs),
        "plans": plan_quality(runs),
        "gate": gate_summary(gate_table(tasks, runs)),
    }
    for name in ("tfidf", "modernbert"):
        path = results / "sprout" / f"{name}.json"
        if path.exists():
            summary.setdefault("sprout", {})[name] = json.loads(path.read_text(encoding="utf-8"))
    if (results / "mast.json").exists():
        summary["mast"] = json.loads((results / "mast.json").read_text(encoding="utf-8"))
    return summary


def train_gate(results: Path, out: Path, price: float | None = None, margin: float = 0.02) -> Path:
    """Fit the shipped gate on every question. Its test scores come from out-of-fold gates."""
    tasks, runs = store.load(results / "grid")
    table = gate_table(tasks, runs)
    gate = Gate.fit(table.x, table.correct, table.extra, table.moves)
    if price is None:
        # aim for the average spend of always using the largest model once
        largest = f"{model_order(runs)[-1]}/solo"
        target = float(table.fixed_cost[largest].mean() - table.total[:, 0].mean())
        price = price_for_budget(*gate.predict(table.x), max(target, 0.01))
    gate.meta = {
        "price": round(float(price), 6),
        "margin": margin,
        "questions": len(table.tasks),
        "models": model_order(runs),
    }
    gate.save(out)
    return out


def fill(text: str, name: str, body: str) -> str:
    """Replace what sits between <!-- name:start --> and <!-- name:end -->."""
    pattern = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.DOTALL)
    if not pattern.search(text):
        return text
    return pattern.sub(lambda m: f"{m.group(1)}{body.strip()}\n{m.group(2)}", text)


def points(value: float) -> str:
    return f"{value * 100:+.0f}"


def _interval(row: dict[str, Any], prefix: str = "") -> str:
    middle = row[f"{prefix}difference"]
    low, high = row[f"{prefix}low"], row[f"{prefix}high"]
    return f"{points(middle)} ({points(low)} to {points(high)})"


def setups_markdown(summary: dict[str, Any]) -> str:
    order = list(SETUP_NAMES)
    rows = sorted(
        summary["setups"],
        key=lambda r: (summary["models"].index(r["model"]), order.index(r["setup"])),
    )
    lines = [
        "| Task | Model | Setup | Correct | Tokens per question | Compute units |",
        "|---|---|---|---:|---:|---:|",
    ]
    for family in FAMILY_NAMES:
        for row in (r for r in rows if r["family"] == family):
            lines.append(
                f"| {FAMILY_NAMES[family]} | {row['model']} | {SETUP_NAMES[row['setup']]} | "
                f"{row['correct']:.0%} | {row['tokens']:,.0f} | {row['cost']:.2f} |"
            )
    return "\n".join(lines)


def matched_markdown(summary: dict[str, Any], setup: str = "team") -> str:
    lines = [
        "| Task | Model | n | Team | One agent, same compute | Difference in points (95% CI) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    if setup == "critic":
        lines[0] = lines[0].replace("Team", "Critic")
    rows = [r for r in summary["matched"] if r["setup"] == setup]
    for family in [*FAMILY_NAMES, "all"]:
        for row in (r for r in rows if r["family"] == family):
            name = FAMILY_NAMES.get(family, "**All tasks**")
            lines.append(
                f"| {name} | {row['model']} | {row['n']} | {row['accuracy']:.0%} | "
                f"{row['matched_accuracy']:.0%} | {_interval(row)} |"
            )
    return "\n".join(lines)


def _pooled(summary: dict[str, Any], setup: str) -> list[dict[str, Any]]:
    return [r for r in summary["matched"] if r["setup"] == setup and r["family"] == "all"]


def headline_markdown(summary: dict[str, Any]) -> str:
    """The claims in the README, worded by what the intervals support."""
    lines = [
        f"Measured on {summary['questions']} questions, {summary['runs']:,} runs and "
        f"{summary['tokens'] / 1e6:.1f} million tokens:",
        "",
    ]
    for row in _pooled(summary, "team"):
        gap = abs(row["difference"]) * 100
        side = "below" if row["difference"] < 0 else "above"
        sure = row["low"] > 0 or row["high"] < 0
        lines.append(
            f"- **On {row['model']}, a planner with workers scored {row['accuracy']:.0%}. "
            f"One agent given the same compute scored {row['matched_accuracy']:.0%}.** "
            f"That is {gap:.0f} "
            f"points {side} (95% interval {points(row['low'])} to {points(row['high'])}"
            + (")." if sure else ", so not a clear difference).")
        )
    gate = summary["gate"]
    lines.append(
        f"- For {gate['oracle']['share']['stay']:.0%} of questions nothing beat stopping after one "
        "small agent: it was already right, or every other setup got it wrong too."
    )
    routers = summary.get("sprout", {})
    if routers:
        name = max(routers, key=lambda r: routers[r]["budgets"][-1]["accuracy"])
        report = routers[name]
        best = report["budgets"][-1]
        big = report["fixed"]["70B"]["accuracy"]
        lines.append(
            f"- Choosing between Llama models on {report['test_prompts']:,} unseen prompts, the "
            f"router reached {best['accuracy']:.1%} with {best['cost_share']:.0%} of the compute "
            f"of always using the 70B model, which scored {big:.1%}."
        )
    return "\n".join(lines)


def gate_note(summary: dict[str, Any]) -> str:
    """Says plainly whether the gate beats random mixing."""
    rows = summary["gate"]["curves"]["full"]
    lifts = [(r["accuracy"] - r["mixing_line"]) * 100 for r in rows]
    clear = sum(r["low"] > r["mixing_line"] for r in rows)
    text = (
        f"Across these budgets the gate scores between {min(lifts):+.0f} and {max(lifts):+.0f} "
        f"points against random mixing, on {summary['gate']['questions']} questions. "
    )
    if clear == len(rows):
        return text + "Every interval lies above the random mix."
    if clear:
        return text + f"The interval lies above the random mix at {clear} of {len(rows)} budgets."
    return text + (
        "Every interval still includes the random mix, so this pilot does not show that the gate "
        "beats it. It needs more questions to learn from."
    )


def partial_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Task | Model | Team | One agent, same compute | Difference in points (95% CI) |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary["matched"]:
        if row["setup"] == "team" and row["family"] in {"bundle", "chain"}:
            lines.append(
                f"| {FAMILY_NAMES[row['family']]} | {row['model']} | {row['partial']:.0%} | "
                f"{row['matched_partial']:.0%} | {_interval(row, 'partial_')} |"
            )
    return "\n".join(lines)


def structure_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Model | Setup | Scored by | Pairs | Bundle gain minus chain gain (95% CI) |",
        "|---|---|---|---:|---:|",
    ]
    metric = {"correct": "all parts right", "partial": "share of parts right"}
    for row in summary["structure"]:
        lines.append(
            f"| {row['model']} | {SETUP_NAMES[row['setup']]} | {metric[row['metric']]} | "
            f"{row['pairs']} | {_interval(row)} |"
        )
    return "\n".join(lines)


def reading_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Price of a token read | Model | Team minus one agent, in points (95% CI) |",
        "|---:|---|---:|",
    ]
    for row in summary["input_weight"]:
        lines.append(f"| {row['input_weight']:g} | {row['model']} | {_interval(row)} |")
    return "\n".join(lines)


def ablation_markdown(summary: dict[str, Any]) -> str:
    gate = summary["gate"]
    target = gate["fixed"][f"{summary['models'][-1]}/solo"]["cost"]
    names = {
        "full": "Question and first attempt",
        "question only": "Question only",
        "no link count": "Without the count of links between parts",
    }
    lines = [
        "| The gate sees | Correct | Compute units | Random mix, same compute |",
        "|---|---:|---:|---:|",
    ]
    for key, curve in gate["curves"].items():
        row = min(curve, key=lambda r: abs(r["cost"] - target))
        lines.append(
            f"| {names[key]} | {row['accuracy']:.0%} | {row['cost']:.2f} | "
            f"{row['mixing_line']:.0%} |"
        )
    return "\n".join(lines)


def mast_markdown(summary: dict[str, Any]) -> str:
    mast = summary.get("mast")
    if not mast:
        return ""
    lines = [
        f"| Failure | Share of {mast['labelled']:,} labelled runs |",
        "|---|---:|",
    ]
    lines += [f"| **{name}** | **{share:.0%}** |" for name, share in mast["groups"].items()]
    lines += [f"| {name} | {share:.0%} |" for name, share in list(mast["modes"].items())[:6]]
    return "\n".join(lines)


def gate_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Compute units | Soloist (95% CI) | Random mix, same compute | Stays solo |",
        "|---:|---:|---:|---:|",
    ]
    for row in summary["gate"]["curves"]["full"]:
        lines.append(
            f"| {row['cost']:.2f} | "
            f"{row['accuracy']:.0%} ({row['low']:.0%} to {row['high']:.0%}) | "
            f"{row['mixing_line']:.0%} | {row['share']['stay']:.0%} |"
        )
    return "\n".join(lines)


def sprout_markdown(summary: dict[str, Any]) -> str:
    routers = summary.get("sprout", {})
    if not routers:
        return ""
    names = {"tfidf": "TF-IDF router", "modernbert": "ModernBERT router"}
    first = next(iter(routers.values()))
    head = " | ".join(names[r] for r in routers)
    lines = [
        f"| Budget (share of always using 70B) | {head} |",
        "|---|" + "---:|" * len(routers),
    ]
    for i, row in enumerate(first["budgets"]):
        cells = []
        for report in routers.values():
            got = report["budgets"][i]
            lift = got["accuracy"] - got["mixing_line"]
            cells.append(f"{got['accuracy']:.1%} at {got['cost_share']:.0%} ({lift * 100:+.1f})")
        lines.append(f"| {row['budget']:.0%} | {' | '.join(cells)} |")
    return "\n".join(lines)


def write_report(results: Path = Path("results")) -> dict[str, Any]:
    from soloist.bench.site import write_site

    summary = summarise(results)
    write_site(*store.load(results / "grid"), summary)
    (results / "summary.json").write_text(
        json.dumps(summary, indent=1, default=float), encoding="utf-8"
    )
    blocks = {
        "headline": headline_markdown(summary),
        "gatenote": gate_note(summary),
        "setups": setups_markdown(summary),
        "team": matched_markdown(summary, "team"),
        "critic": matched_markdown(summary, "critic"),
        "partial": partial_markdown(summary),
        "structure": structure_markdown(summary),
        "reading": reading_markdown(summary),
        "ablation": ablation_markdown(summary),
        "mast": mast_markdown(summary),
        "gate": gate_markdown(summary),
        "sprout": sprout_markdown(summary),
    }
    for path in (Path("README.md"), *sorted(Path("docs").glob("*.md"))):
        if path.exists():
            text = path.read_text(encoding="utf-8")
            for name, body in blocks.items():
                text = fill(text, name, body)
            path.write_text(text, encoding="utf-8")
    try:
        from soloist.bench.charts import draw_all
    except ImportError:
        print("charts skipped: pip install 'soloist-orchestrator[plots]'")
    else:
        draw_all(summary, Path("docs/img"))
    print(f"{summary['runs']} runs of {summary['questions']} questions summarised")
    return summary


__all__ = ["fill", "summarise", "train_gate", "write_report"]
