from __future__ import annotations

from vitbaih.domain.models import AccountSummary, DatasetBenchmarks, HybridPreview


def build_hybrid_preview(
    summary: AccountSummary,
    benchmarks: DatasetBenchmarks,
) -> HybridPreview:
    features = [
        f"Mean transaction amount: {summary.average_transaction_amount}",
        f"Transaction count: {summary.total_transactions}",
        f"Debit/credit ratio: {summary.debit_credit_ratio}",
        f"Online share: {summary.channel_distribution['online']}",
        f"Average balance: {summary.average_account_balance}",
        f"Balance volatility: {summary.balance_volatility}",
        f"Average login attempts: {summary.average_login_attempts}",
        f"Average gap hours: {summary.average_gap_hours}",
    ]
    benefits = [
        "A CatBoost model could turn these signals into a stable probability score instead of relying on prose-only ranking.",
        (
            f"For this account, balance and activity sit { _relative_feature_read(summary, benchmarks) }, "
            "which is exactly the type of trade-off a hybrid model can learn more consistently."
        ),
        "The Phase 2 ranking layer can score all products the same way every time, improving repeatability for demos and RM handoff.",
    ]
    return HybridPreview(
        status="Phase 2 preview only - ML model not trained yet",
        engineered_features=features,
        expected_benefits=benefits,
        next_step="Train CatBoost on proxy targets, then replace this preview with calibrated product scores and compare directly against Option 1.",
    )


def _relative_feature_read(
    summary: AccountSummary,
    benchmarks: DatasetBenchmarks,
) -> str:
    balance = summary.average_account_balance
    activity = summary.total_transactions
    if balance >= benchmarks.metric("average_account_balance").p75:
        balance_band = "above the upper quartile"
    elif balance <= benchmarks.metric("average_account_balance").p25:
        balance_band = "in the lower balance quartile"
    else:
        balance_band = "near the middle band"

    if activity >= benchmarks.metric("total_transactions").p75:
        activity_band = "high-activity territory"
    elif activity <= benchmarks.metric("total_transactions").p25:
        activity_band = "lower-activity territory"
    else:
        activity_band = "moderate activity territory"
    return f"{balance_band} while remaining in {activity_band}"
