from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ProxyTargetMetadata:
    target_name: str
    definition: str
    threshold: float
    positive_rate: float


@dataclass(frozen=True)
class ProxyTargetArtifacts:
    score_frame: pd.DataFrame
    target_frame: pd.DataFrame
    metadata: dict[str, ProxyTargetMetadata]


TARGET_DEFINITIONS = {
    "high_value_customer": "Proxy for customers with stronger balances and larger transaction values.",
    "high_activity_customer": "Proxy for customers with more frequent and engaged transaction behavior.",
    "credit_worthiness_proxy": "Proxy for customers showing steadier balances, manageable access friction, and healthier operating patterns.",
}


def build_proxy_targets(feature_frame: pd.DataFrame) -> ProxyTargetArtifacts:
    balance_rank = _rank(feature_frame["average_balance"])
    mean_amount_rank = _rank(feature_frame["mean_transaction_amount"])
    max_amount_rank = _rank(feature_frame["max_transaction_amount"])
    activity_rank = _rank(feature_frame["transaction_count"])
    frequency_rank = _rank(feature_frame["transaction_frequency_per_day"])
    online_rank = _rank(feature_frame["online_share"])
    merchant_rank = _rank(feature_frame["unique_merchants"])
    inverse_login_rank = 1 - _rank(feature_frame["average_login_attempts"])
    stability_rank = _rank(feature_frame["balance_stability_ratio"])
    inverse_recency_rank = 1 - _rank(feature_frame["recency_gap_hours"])
    credit_mix_rank = _rank(feature_frame["credit_ratio"])
    duration_rank = 1 - _rank(feature_frame["average_transaction_duration"])

    score_frame = pd.DataFrame(
        {
            "high_value_customer": (
                0.45 * balance_rank
                + 0.25 * mean_amount_rank
                + 0.15 * max_amount_rank
                + 0.15 * stability_rank
            ),
            "high_activity_customer": (
                0.40 * activity_rank
                + 0.30 * frequency_rank
                + 0.20 * online_rank
                + 0.10 * merchant_rank
            ),
            "credit_worthiness_proxy": (
                0.35 * balance_rank
                + 0.25 * inverse_login_rank
                + 0.20 * stability_rank
                + 0.10 * inverse_recency_rank
                + 0.05 * credit_mix_rank
                + 0.05 * duration_rank
            ),
        },
        index=feature_frame.index,
    )

    target_frame = pd.DataFrame(index=feature_frame.index)
    metadata: dict[str, ProxyTargetMetadata] = {}

    for target_name in score_frame.columns:
        threshold = round(float(score_frame[target_name].quantile(0.70)), 4)
        labels = (score_frame[target_name] >= threshold).astype(int)
        target_frame[target_name] = labels
        metadata[target_name] = ProxyTargetMetadata(
            target_name=target_name,
            definition=TARGET_DEFINITIONS[target_name],
            threshold=threshold,
            positive_rate=round(float(labels.mean()), 4),
        )

    return ProxyTargetArtifacts(
        score_frame=score_frame.round(4),
        target_frame=target_frame,
        metadata=metadata,
    )


def _rank(series: pd.Series) -> pd.Series:
    if len(series) == 1:
        return pd.Series([1.0], index=series.index)
    return series.rank(method="average", pct=True)
