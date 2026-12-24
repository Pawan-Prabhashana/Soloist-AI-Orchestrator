"""TF-IDF router: the simple model that a fine-tuned encoder has to justify itself against."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from soloist.router.sprout import Outcomes


class TfidfRouter:
    """One accuracy model and one log-token model per LLM."""

    def __init__(self, components: int = 256, seed: int = 0):
        self.features = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=60_000),
            TruncatedSVD(components, random_state=seed),
            StandardScaler(),
        )

    def _encode(self, prompts: list[str], fit: bool = False) -> np.ndarray:
        clipped = [p[:4000] for p in prompts]
        dense = self.features.fit_transform(clipped) if fit else self.features.transform(clipped)
        length = np.log1p([[len(p)] for p in prompts])
        return np.hstack([dense, length - 6.0])

    def fit(self, data: Outcomes) -> TfidfRouter:
        x = self._encode(data.prompts, fit=True)
        self.models = data.models
        self.accuracy = [
            LogisticRegression(C=0.1, max_iter=500).fit(x, data.correct[:, j])
            for j in range(len(data.models))
        ]
        self.tokens = Ridge(alpha=10.0).fit(x, np.log1p(data.completion_tokens))
        return self

    def predict(self, prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        x = self._encode(prompts)
        chance = np.stack([m.predict_proba(x)[:, 1] for m in self.accuracy], 1)
        return chance, np.expm1(self.tokens.predict(x)).clip(1)
