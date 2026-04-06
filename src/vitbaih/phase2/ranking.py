from __future__ import annotations

from vitbaih.domain.models import AccountSummary, DatasetBenchmarks, ProductRecommendation


def rank_phase2_products(
    summary: AccountSummary,
    feature_row: dict[str, object],
    proxy_probabilities: dict[str, float],
    benchmarks: DatasetBenchmarks,
) -> list[ProductRecommendation]:
    candidates = [
        _premium_savings(summary, feature_row, proxy_probabilities, benchmarks),
        _fixed_deposit(summary, feature_row, proxy_probabilities, benchmarks),
        _rewards_credit_card(summary, feature_row, proxy_probabilities, benchmarks),
        _digital_banking_bundle(summary, feature_row, proxy_probabilities, benchmarks),
        _senior_citizen_plan(summary, feature_row, proxy_probabilities, benchmarks),
        _student_starter_bundle(summary, feature_row, proxy_probabilities, benchmarks),
    ]
    valid = [candidate for candidate in candidates if candidate is not None]
    valid.sort(key=lambda item: item.score, reverse=True)
    return valid[:3]


def _premium_savings(summary, feature_row, proxy, benchmarks):
    score = (
        0.55 * proxy["high_value_customer"]
        + 0.25 * proxy["credit_worthiness_proxy"]
        + 0.20 * proxy["high_activity_customer"]
    )
    if summary.average_account_balance >= benchmarks.metric("average_account_balance").p50:
        score += 0.08
    reason = (
        f"Hybrid score leans on {_band(proxy['high_value_customer'])} high-value potential, "
        f"{_band(proxy['credit_worthiness_proxy'])} operating quality, and visible balance support."
    )
    return _product(
        "premium_savings",
        "Premium Savings Account",
        score,
        reason,
        "Pitch this as a better fit for ongoing balances, using the model-backed view that this account sits closer to the higher-value segment.",
        "Proxy labels are still synthetic, so this is a stronger decision aid than Phase 1 but not a production-grade suitability decision.",
    )


def _fixed_deposit(summary, feature_row, proxy, benchmarks):
    score = (
        0.60 * proxy["high_value_customer"]
        + 0.30 * proxy["credit_worthiness_proxy"]
        + 0.10 * (1 - proxy["high_activity_customer"])
    )
    if summary.transaction_frequency_per_day <= benchmarks.metric("transaction_frequency_per_day").p50:
        score += 0.08
    if summary.average_account_balance < benchmarks.metric("average_account_balance").p50:
        score -= 0.05
    reason = (
        f"Hybrid ranking favors a parked-balance profile here because value depth reads {_band(proxy['high_value_customer'])} "
        f"while activity pressure stays {_band(proxy['high_activity_customer'])}."
    )
    return _product(
        "fixed_deposit",
        "Fixed Deposit",
        score,
        reason,
        "Lead with idle-balance protection and income stability, anchored on the model seeing more value depth than daily transaction need.",
        "The model still does not know the customer's real liquidity needs or external holdings.",
    )


def _rewards_credit_card(summary, feature_row, proxy, benchmarks):
    score = (
        0.50 * proxy["high_activity_customer"]
        + 0.35 * proxy["credit_worthiness_proxy"]
        + 0.15 * proxy["high_value_customer"]
    )
    if summary.debit_count > summary.credit_count:
        score += 0.08
    if summary.max_login_attempts > 2:
        score -= 0.06
    reason = (
        f"The hybrid model sees {_band(proxy['high_activity_customer'])} activity "
        f"with {_band(proxy['credit_worthiness_proxy'])} operating quality, which is still more grounded than the narrative-only Phase 1 signal."
    )
    return _product(
        "rewards_credit_card",
        "Rewards Credit Card",
        score,
        reason,
        "Focus on shifting existing debit-led behavior into rewards and payment convenience, not on claiming pre-approved credit quality.",
        "This remains a credit-worthiness proxy, not a real underwriting result.",
    )


def _digital_banking_bundle(summary, feature_row, proxy, benchmarks):
    online_share = float(feature_row["online_share"])
    score = (
        0.60 * proxy["high_activity_customer"]
        + 0.20 * proxy["credit_worthiness_proxy"]
        + 0.20 * online_share
    )
    if online_share >= 0.40:
        score += 0.10
    reason = (
        f"Online share is {online_share:.2f} and activity intensity reads {_band(proxy['high_activity_customer'])}, "
        "so the hybrid system sees a stronger digital engagement fit than Phase 1's simple channel heuristic."
    )
    return _product(
        "digital_banking_bundle",
        "Digital Banking Bundle",
        score,
        reason,
        "Position the offer around convenience and responsiveness because both channel behavior and the activity model support a digital-first pitch.",
        "Digital usage is inferred from transaction channels only, not from app adoption or campaign response history.",
    )


def _senior_citizen_plan(summary, feature_row, proxy, benchmarks):
    if summary.customer_age < 60:
        return None
    score = (
        0.50 * proxy["high_value_customer"]
        + 0.35 * proxy["credit_worthiness_proxy"]
        + 0.15 * (1 - proxy["high_activity_customer"])
        + 0.08
    )
    reason = (
        f"Age makes this product eligible, and the hybrid scores for value and operating stability both read "
        f"{_band(proxy['high_value_customer'])} / {_band(proxy['credit_worthiness_proxy'])}."
    )
    return _product(
        "senior_citizen_plan",
        "Senior Citizen Savings Plan",
        score,
        reason,
        "Use a trust-based pitch that emphasizes steady savings behavior and service confidence.",
        "The model does not observe retirement income needs, dependents, or existing term products.",
    )


def _student_starter_bundle(summary, feature_row, proxy, benchmarks):
    if summary.customer_occupation != "Student":
        return None
    online_share = float(feature_row["online_share"])
    score = (
        0.55 * proxy["high_activity_customer"]
        + 0.25 * online_share
        + 0.20 * (1 - proxy["high_value_customer"])
        + 0.08
    )
    reason = (
        f"Student occupation is explicitly eligible, and the model still sees {_band(proxy['high_activity_customer'])} engagement "
        f"without forcing a premium balance profile."
    )
    return _product(
        "student_starter_bundle",
        "Student Starter Bundle",
        score,
        reason,
        "Keep this practical and low-friction, with emphasis on convenience, onboarding ease, and early relationship building.",
        "This is a segment fit signal only and does not confirm product ownership elsewhere.",
    )


def _product(code, name, raw_score, reason, rm_pitch, caution):
    score = round(min(max(raw_score, 0.0), 0.98), 4)
    if score >= 0.72:
        fit = "High fit"
    elif score >= 0.48:
        fit = "Medium fit"
    else:
        fit = "Low fit"
    return ProductRecommendation(
        product_code=code,
        product_name=name,
        score=score,
        fit_label=fit,
        reason=reason,
        rm_pitch=rm_pitch,
        caution=caution,
    )


def _band(probability: float) -> str:
    if probability >= 0.75:
        return "very strong"
    if probability >= 0.55:
        return "strong"
    if probability >= 0.35:
        return "moderate"
    if probability >= 0.15:
        return "limited"
    return "weak"
