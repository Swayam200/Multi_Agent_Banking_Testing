from __future__ import annotations

import pandas as pd

from vitbaih.domain.models import ClassificationMetrics


def compute_classification_metrics(
    y_true: pd.Series,
    probabilities: pd.Series,
    *,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    actual = y_true.astype(int)
    predicted = (probabilities >= threshold).astype(int)

    tp = int(((predicted == 1) & (actual == 1)).sum())
    tn = int(((predicted == 0) & (actual == 0)).sum())
    fp = int(((predicted == 1) & (actual == 0)).sum())
    fn = int(((predicted == 0) & (actual == 1)).sum())
    total = max(len(actual), 1)

    accuracy = round((tp + tn) / total, 4)
    precision = round(tp / max(tp + fp, 1), 4)
    recall = round(tp / max(tp + fn, 1), 4)
    auc_roc = round(_auc_roc(actual, probabilities), 4)
    positive_rate = round(float(actual.mean()), 4)

    return ClassificationMetrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        auc_roc=auc_roc,
        positive_rate=positive_rate,
    )


def _auc_roc(y_true: pd.Series, probabilities: pd.Series) -> float:
    positives = int((y_true == 1).sum())
    negatives = int((y_true == 0).sum())
    if positives == 0 or negatives == 0:
        return 0.5

    ranks = probabilities.rank(method="average")
    positive_rank_sum = float(ranks[y_true == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
