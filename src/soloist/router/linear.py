from __future__ import annotations

from inspect import signature

from sklearn.linear_model import LogisticRegression


def logistic(strength: float, max_iter: int = 1000) -> LogisticRegression:
    """L2 logistic regression. scikit-learn 1.10 replaced C with alpha = 1 / C."""
    if "alpha" in signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1 / strength, max_iter=max_iter)
    return LogisticRegression(C=strength, max_iter=max_iter)
