"""Counts why multi-agent runs fail, using the MAST annotations.

    python scripts/mast_failures.py

Reads mcemri/MAST-Data (CC BY 4.0) and writes results/mast.json. The labels come from an LLM
judge, as the dataset card says, so treat the shares as approximate.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from soloist.tasks.hub import fetch

REPO, REVISION = "mcemri/MAST-Data", "95118ac951421753cf1deb87ddea3b01e693c41b"
MODES = {
    "1.1": "Disobey task specification",
    "1.2": "Disobey role specification",
    "1.3": "Step repetition",
    "1.4": "Loss of conversation history",
    "1.5": "Unaware of termination conditions",
    "2.1": "Conversation reset",
    "2.2": "Fail to ask for clarification",
    "2.3": "Task derailment",
    "2.4": "Information withholding",
    "2.5": "Ignored other agent's input",
    "2.6": "Reasoning-action mismatch",
    "3.1": "Premature termination",
    "3.2": "No or incomplete verification",
    "3.3": "Incorrect verification",
}
GROUPS = {"1": "Specification", "2": "Between agents", "3": "Verification"}


def main() -> None:
    path = fetch(REPO, "MAD_full_dataset.json", REVISION)
    rows = json.loads(path.read_text(encoding="utf-8"))
    labelled = [
        {code for code, value in row["mast_annotation"].items() if value == 1}
        for row in rows
        if any(value is not None for value in row["mast_annotation"].values())
    ]
    n = len(labelled)
    modes = Counter(code for codes in labelled for code in codes)
    groups = Counter(g for codes in labelled for g in {c[0] for c in codes})
    summary = {
        "traces": len(rows),
        "labelled": n,
        "any_failure": sum(bool(c) for c in labelled) / n,
        "groups": {GROUPS[g]: groups[g] / n for g in sorted(GROUPS)},
        "modes": {MODES[c]: modes[c] / n for c in sorted(MODES, key=lambda c: -modes[c])},
    }
    target = Path("results/mast.json")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{n} labelled traces, {summary['any_failure']:.0%} with at least one failure")
    for name, share in summary["groups"].items():
        print(f"{share:>6.1%}  {name}")
    for name, share in summary["modes"].items():
        print(f"  {share:>6.1%}  {name}")


if __name__ == "__main__":
    main()
