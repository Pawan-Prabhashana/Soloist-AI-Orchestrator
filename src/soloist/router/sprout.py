"""SPROUT as a routing problem: which model should answer this prompt?

SPROUT holds the answers of 13 models to the same prompts, each scored by a judge, with token
counts. That is enough to train and test a model picker without running a single model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soloist.ledger import INPUT_WEIGHT
from soloist.tasks import hub

REPO = ("CARROT-LLM-Routing/SPROUT", "d54e3cda2189ca1ed13a877a44ed34736c4b6920")
FILES = {
    "train": [f"data/train-0000{i}-of-00003.parquet" for i in range(3)],
    "validation": ["data/validation-00000-of-00001.parquet"],
    "test": ["data/test-00000-of-00001.parquet"],
}
PASS_MARK = 0.5

# models with a published size, so compute can be stated in the same units as our own runs
LLAMA = {
    "wxai-llama-3-2-1b-instruct": 1.0,
    "wxai-llama-3-2-3b-instruct": 3.0,
    "wxai-llama-3-1-8b-instruct": 8.0,
    "wxai-llama-3-3-70b-instruct": 70.0,
    "wxai-llama-3-405b-instruct": 405.0,
}
SHORT = {
    "wxai-llama-3-2-1b-instruct": "1B",
    "wxai-llama-3-2-3b-instruct": "3B",
    "wxai-llama-3-1-8b-instruct": "8B",
    "wxai-llama-3-3-70b-instruct": "70B",
    "wxai-llama-3-405b-instruct": "405B",
}


@dataclass(frozen=True)
class Outcomes:
    """Rows are prompts, columns are models."""

    prompts: list[str]
    source: list[str]
    models: list[str]
    correct: np.ndarray
    prompt_tokens: np.ndarray
    completion_tokens: np.ndarray

    def __len__(self) -> int:
        return len(self.prompts)

    def pick(self, models: list[str]) -> Outcomes:
        cols = [self.models.index(m) for m in models]
        return Outcomes(
            self.prompts,
            self.source,
            list(models),
            self.correct[:, cols],
            self.prompt_tokens[:, cols],
            self.completion_tokens[:, cols],
        )

    def rows(self, keep: np.ndarray) -> Outcomes:
        index = np.flatnonzero(keep) if keep.dtype == bool else keep
        return Outcomes(
            [self.prompts[i] for i in index],
            [self.source[i] for i in index],
            self.models,
            self.correct[index],
            self.prompt_tokens[index],
            self.completion_tokens[index],
        )

    def cost(self, sizes: dict[str, float], input_weight: float = INPUT_WEIGHT) -> np.ndarray:
        size = np.array([sizes[m] for m in self.models])
        return size * (self.completion_tokens + input_weight * self.prompt_tokens) / 1000.0


def _tidy(path: Path) -> pd.DataFrame:
    raw = pd.read_parquet(path)
    names = [c for c in raw.columns if raw[c].map(lambda v: isinstance(v, dict)).all()]
    tidy = raw[["dataset", "prompt"]].copy()
    for name in names:
        for field, short in (
            ("score", "score"),
            ("num_input_tokens", "in"),
            ("num_output_tokens", "out"),
        ):
            tidy[f"{name}|{short}"] = [v[field] for v in raw[name]]
    return tidy


def load(split: str) -> Outcomes:
    """Load one split, keeping a slim copy so later runs skip the full responses."""
    repo, rev = REPO
    slim = hub.DATA_DIR / "sprout" / f"{split}.parquet"
    if not slim.exists():
        slim.parent.mkdir(parents=True, exist_ok=True)
        parts = [_tidy(hub.fetch(repo, name, rev)) for name in FILES[split]]
        pd.concat(parts, ignore_index=True).to_parquet(slim)
    frame = pd.read_parquet(slim)
    models = [c.split("|")[0] for c in frame.columns if c.endswith("|score")]
    return Outcomes(
        prompts=frame["prompt"].tolist(),
        source=frame["dataset"].tolist(),
        models=models,
        correct=np.stack([frame[f"{m}|score"] >= PASS_MARK for m in models], 1).astype(np.float32),
        prompt_tokens=np.stack([frame[f"{m}|in"] for m in models], 1).astype(np.float32),
        completion_tokens=np.stack([frame[f"{m}|out"] for m in models], 1).astype(np.float32),
    )


def without_overlap(train: Outcomes, *held_out: Outcomes) -> Outcomes:
    """Drop training prompts that also appear in a held-out split."""
    seen = {" ".join(p.split()) for split in held_out for p in split.prompts}
    return train.rows(np.array([" ".join(p.split()) not in seen for p in train.prompts]))
