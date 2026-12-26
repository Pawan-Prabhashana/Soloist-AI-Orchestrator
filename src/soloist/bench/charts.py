"""Static charts for the README, drawn from results/summary.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

INK, SOFT, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": BASE,
    "axes.labelcolor": SOFT,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1,
    "xtick.color": SOFT,
    "ytick.color": SOFT,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "svg.hashsalt": "soloist",
    "svg.fonttype": "path",
}

SHORT_FAMILY = {
    "bundle": "Bundle",
    "chain": "Chain",
    "gsm8k": "GSM8K",
    "mbpp": "MBPP",
    "musique": "MuSiQue",
    "frames": "FRAMES",
    "all": "All tasks",
}
MODEL_COLOURS = (BLUE, ORANGE, AQUA, YELLOW)


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white", bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def team_chart(summary: dict[str, Any], path: Path) -> None:
    """Team minus one agent at equal compute, in points, per task family."""
    rows = [r for r in summary["matched"] if r["setup"] == "team"]
    families = [f for f in SHORT_FAMILY if any(r["family"] == f for r in rows)]
    models = [m for m in summary["models"] if any(r["model"] == m for r in rows)]
    if len(models) > len(MODEL_COLOURS):
        raise ValueError(f"the team chart can show {len(MODEL_COLOURS)} models, got {len(models)}")
    row_height = max(0.75, 0.3 * len(models))
    gap = min(0.26, 0.72 / len(models))
    figure, axis = plt.subplots(figsize=(8, row_height * len(families) + 1.6))
    for k, model in enumerate(models):
        offset = (k - (len(models) - 1) / 2) * gap
        for i, family in enumerate(families):
            row = next((r for r in rows if r["model"] == model and r["family"] == family), None)
            if row is None:
                continue
            y = len(families) - 1 - i - offset
            low, mid, high = (row[key] * 100 for key in ("low", "difference", "high"))
            colour = MODEL_COLOURS[k]
            axis.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
            axis.plot(mid, y, "o", color=colour, markersize=9, mec="white", mew=2)
    axis.axvline(0, color=SOFT, linewidth=1.5, dashes=(4, 3))
    axis.set_yticks(range(len(families)), [SHORT_FAMILY[f] for f in reversed(families)])
    axis.tick_params(axis="y", labelsize=11.5, labelcolor=INK)
    axis.grid(axis="y", visible=False)
    axis.spines["left"].set_visible(False)
    axis.set_ylim(-0.6, len(families) - 0.4)
    axis.set_xlabel(
        "Difference in points, with 95% interval. Left: one agent wins. Right: team wins."
    )
    axis.set_title("A team against one agent given the same compute")
    handles = [
        plt.Line2D([], [], color=MODEL_COLOURS[k], marker="o", markersize=8, linewidth=2, label=m)
        for k, m in enumerate(models)
    ]
    axis.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(figure, path)


def gate_chart(summary: dict[str, Any], path: Path) -> None:
    """Accuracy against compute: Soloist's curve over every fixed setup."""
    gate = summary["gate"]
    names = {"solo": "solo", "tries": "tries", "team": "team", "critic": "critic"}
    figure, axis = plt.subplots(figsize=(8, 4.8))
    curve = gate["curves"]["full"]
    axis.fill_between(
        [r["cost"] for r in curve],
        [r["low"] * 100 for r in curve],
        [r["high"] * 100 for r in curve],
        color=BLUE,
        alpha=0.1,
        linewidth=0,
    )
    axis.plot(
        [r["cost"] for r in curve],
        [r["accuracy"] * 100 for r in curve],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=7,
        mec="white",
        mew=1.5,
        label="Soloist, on questions it had not seen",
    )
    for k, (name, fixed) in enumerate(gate["fixed"].items()):
        model, _, setup = name.rpartition("/")
        axis.plot(
            fixed["cost"],
            fixed["accuracy"] * 100,
            "D",
            color=ORANGE,
            markersize=8,
            mec="white",
            mew=1.5,
            label="One setup for every question" if k == 0 else None,
        )
        axis.annotate(
            f"{model.removeprefix('qwen3.5-')} {names[setup]}",
            (fixed["cost"], fixed["accuracy"] * 100),
            xytext=(8, -4),
            textcoords="offset points",
            fontsize=9.5,
            color=SOFT,
        )
    axis.set_xscale("log")
    costs = [r["cost"] for r in (*curve, *gate["fixed"].values())]
    ticks = [2.0**k for k in range(-4, 8) if min(costs) / 2 <= 2.0**k <= max(costs) * 2]
    axis.set_xticks(ticks, [f"{t:g}" for t in ticks])
    axis.minorticks_off()
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axis.set_xlabel("Compute units per question (log scale)")
    axis.set_title("Accuracy for the compute spent")
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.16), ncols=2)
    _save(figure, path)


def sprout_chart(summary: dict[str, Any], path: Path) -> None:
    """Model picking on SPROUT: router curves, fixed models and the perfect picker."""
    routers = summary.get("sprout")
    if not routers:
        return
    figure, axis = plt.subplots(figsize=(8, 4.8))
    names = {"tfidf": "TF-IDF router", "modernbert": "ModernBERT router"}
    first = next(iter(routers.values()))
    for (key, report), colour in zip(routers.items(), (AQUA, BLUE)):
        curve = sorted((c, a) for c, a in report["curve"] if c <= 1.05)
        axis.plot(
            [c * 100 for c, _ in curve],
            [a * 100 for _, a in curve],
            color=colour,
            linewidth=2,
            label=names[key],
        )
    shown = [(n, f) for n, f in first["fixed"].items() if f["cost_share"] <= 1.05]
    axis.plot(
        [f["cost_share"] * 100 for _, f in shown],
        [f["accuracy"] * 100 for _, f in shown],
        "D",
        color=ORANGE,
        markersize=8,
        mec="white",
        mew=1.5,
        label="Always the same Llama model",
    )
    for name, fixed in shown:
        axis.annotate(
            name,
            (fixed["cost_share"] * 100, fixed["accuracy"] * 100),
            xytext=(7, -13),
            textcoords="offset points",
            fontsize=9.5,
            color=SOFT,
        )
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axis.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axis.set_xlabel("Compute, as a share of always using Llama 3.3 70B")
    axis.set_title(f"Picking a model on {first['test_prompts']:,} unseen SPROUT prompts")
    axis.legend(frameon=False, loc="lower right")
    _save(figure, path)


def draw_all(summary: dict[str, Any], folder: Path) -> None:
    with plt.rc_context(STYLE):
        team_chart(summary, folder / "team.svg")
        gate_chart(summary, folder / "gate.svg")
        sprout_chart(summary, folder / "sprout.svg")
