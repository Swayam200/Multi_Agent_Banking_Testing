from __future__ import annotations

from vitbaih.domain.models import (
    AccountSummary,
    DatasetBenchmarks,
    Phase1RecommendationResult,
    ProductRecommendation,
)
from vitbaih.phase1.prompts import build_phase1_prompt


class Phase1BaselineEngine:
    """Deterministic offline baseline that mirrors the LLM-only workflow structure."""

    def __init__(self, benchmarks: DatasetBenchmarks) -> None:
        self.benchmarks = benchmarks

    def evaluate(self, summary: AccountSummary) -> Phase1RecommendationResult:
        recommendations = self._rank_recommendations(summary)
        insights = self._derive_insights(summary)
        financial_profile = self._build_financial_profile(summary)
        limitations = self._build_limitations(summary)
        explanation = self._build_explanation(summary, recommendations, insights)
        rm_pitch_strategy = self._build_rm_pitch(summary, recommendations)
        prompt = build_phase1_prompt(summary, self.benchmarks)
        return Phase1RecommendationResult(
            financial_profile=financial_profile,
            insights=insights,
            recommendations=recommendations,
            explanation=explanation,
            rm_pitch_strategy=rm_pitch_strategy,
            prompt=prompt,
            limitations=limitations,
        )

    def _build_financial_profile(self, summary: AccountSummary) -> str:
        activity_label = self._activity_label(summary)
        balance_label = self._balance_label(summary)
        channel_label = self._channel_label(summary)
        return (
            f"{activity_label} {channel_label} customer with "
            f"{balance_label} balance posture"
        )

    def _derive_insights(self, summary: AccountSummary) -> list[str]:
        insights = [
            (
                f"The account shows {summary.total_transactions} transactions, which is "
                f"{self._relative_band(summary.total_transactions, 'total_transactions')} for this dataset."
            ),
            (
                f"Average balance is {summary.average_account_balance}, placing the customer "
                f"{self._relative_band(summary.average_account_balance, 'average_account_balance')} on balance capacity."
            ),
            (
                f"Usage is {self._channel_sentence(summary)}, suggesting the customer currently prefers "
                f"{self._channel_label(summary)} servicing patterns."
            ),
        ]
        if summary.debit_count > summary.credit_count:
            insights.append(
                "The transaction mix is debit-led, which gives the baseline a spending-oriented signal but not a true product-purchase label."
            )
        if summary.max_login_attempts >= 3:
            insights.append(
                "Repeated login attempts appear elevated, so any recommendation should be framed carefully because access friction may affect conversion."
            )
        else:
            insights.append(
                "Login behavior looks stable, which removes one source of operational uncertainty from the baseline recommendation."
            )
        if summary.customer_occupation == "Student":
            insights.append(
                "Occupation indicates a student segment, which can support entry-level product positioning but does not confirm income strength."
            )
        elif summary.customer_age >= 60:
            insights.append(
                "Customer age suggests a senior segment, which may make stability-oriented savings products more relevant."
            )
        return insights

    def _rank_recommendations(self, summary: AccountSummary) -> list[ProductRecommendation]:
        candidates = [
            self._score_premium_savings(summary),
            self._score_fixed_deposit(summary),
            self._score_rewards_credit_card(summary),
            self._score_digital_banking_bundle(summary),
            self._score_senior_plan(summary),
            self._score_student_bundle(summary),
        ]
        ordered = sorted(candidates, key=lambda item: item.score, reverse=True)
        return ordered[:3]

    def _score_premium_savings(self, summary: AccountSummary) -> ProductRecommendation:
        score = 0.15
        reasons: list[str] = []
        if summary.average_account_balance >= self.benchmarks.metric("average_account_balance").p75:
            score += 0.35
            reasons.append("balance sits in the upper quartile")
        if summary.total_transactions >= self.benchmarks.metric("total_transactions").p50:
            score += 0.15
            reasons.append("activity is at least dataset-median")
        if summary.max_login_attempts <= 2:
            score += 0.1
            reasons.append("login friction is limited")
        if summary.average_transaction_amount >= self.benchmarks.metric("average_transaction_amount").p50:
            score += 0.1
            reasons.append("transaction sizes are above the dataset midpoint")
        reason = self._join_reasons(reasons, "The account shows enough balance depth and operational stability for a stronger savings conversation.")
        return self._recommendation(
            product_code="premium_savings",
            product_name="Premium Savings Account",
            score=score,
            reason=reason,
            rm_pitch="Lead with stronger day-to-day balance capacity and position the offer as a better home for ongoing funds.",
            caution="The baseline cannot confirm broader wealth holdings outside this account.",
        )

    def _score_fixed_deposit(self, summary: AccountSummary) -> ProductRecommendation:
        score = 0.1
        reasons: list[str] = []
        if summary.average_account_balance >= self.benchmarks.metric("average_account_balance").p75:
            score += 0.35
            reasons.append("balance is comfortably above the upper-quartile threshold")
        if summary.transaction_frequency_per_day <= self.benchmarks.metric("transaction_frequency_per_day").p25:
            score += 0.25
            reasons.append("transaction frequency is relatively low")
        if summary.channel_distribution["branch"] >= 0.3 or summary.channel_distribution["atm"] >= 0.3:
            score += 0.1
            reasons.append("servicing behavior is not purely app-first")
        if summary.credit_count <= max(summary.debit_count, 1):
            score += 0.05
            reasons.append("cash flow does not suggest frequent incoming movements")
        reason = self._join_reasons(reasons, "The account appears suitable for a parked-balance conversation.")
        return self._recommendation(
            product_code="fixed_deposit",
            product_name="Fixed Deposit",
            score=score,
            reason=reason,
            rm_pitch="Position this as a stability product for funds that are not being used frequently in day-to-day transactions.",
            caution="The baseline cannot distinguish whether balance volatility reflects genuine spare cash or short-term movement.",
        )

    def _score_rewards_credit_card(self, summary: AccountSummary) -> ProductRecommendation:
        score = 0.1
        reasons: list[str] = []
        if summary.debit_count > summary.credit_count:
            score += 0.25
            reasons.append("debit transactions dominate the account pattern")
        if summary.average_transaction_amount >= self.benchmarks.metric("average_transaction_amount").p50:
            score += 0.15
            reasons.append("average spend size is at least median")
        if summary.total_transactions >= self.benchmarks.metric("total_transactions").p50:
            score += 0.15
            reasons.append("transaction volume is reasonably active")
        if summary.max_login_attempts <= 2:
            score += 0.1
            reasons.append("operational behavior looks stable")
        if summary.average_account_balance >= self.benchmarks.metric("average_account_balance").p50:
            score += 0.1
            reasons.append("balance support is not weak relative to peers")
        reason = self._join_reasons(reasons, "The baseline sees spending activity that could support a card conversation.")
        return self._recommendation(
            product_code="rewards_credit_card",
            product_name="Rewards Credit Card",
            score=score,
            reason=reason,
            rm_pitch="Frame the conversation around shifting existing spend into rewards and convenience rather than entirely new behavior.",
            caution="Without repayment labels or bureau data, this is only a behavioral fit signal, not a credit approval view.",
        )

    def _score_digital_banking_bundle(self, summary: AccountSummary) -> ProductRecommendation:
        score = 0.1
        reasons: list[str] = []
        if summary.channel_distribution["online"] >= 0.4:
            score += 0.35
            reasons.append("online usage is materially high")
        if summary.customer_age <= self.benchmarks.metric("customer_age").p50:
            score += 0.1
            reasons.append("customer is younger than the dataset median")
        if summary.total_transactions >= self.benchmarks.metric("total_transactions").p50:
            score += 0.15
            reasons.append("activity level is solid enough for digital engagement")
        if summary.max_login_attempts <= 2:
            score += 0.1
            reasons.append("login behavior does not show much friction")
        reason = self._join_reasons(reasons, "The customer appears responsive to app-first servicing.")
        return self._recommendation(
            product_code="digital_banking_bundle",
            product_name="Digital Banking Bundle",
            score=score,
            reason=reason,
            rm_pitch="Lead with convenience, self-service speed, and bundled digital servicing rather than a balance-heavy pitch.",
            caution="The baseline infers digital comfort from channel mix only and cannot confirm product adoption intent.",
        )

    def _score_senior_plan(self, summary: AccountSummary) -> ProductRecommendation:
        score = 0.0
        reasons: list[str] = []
        if summary.customer_age >= 60:
            score += 0.45
            reasons.append("customer is in a senior age band")
        if summary.average_account_balance >= self.benchmarks.metric("average_account_balance").p50:
            score += 0.2
            reasons.append("balance level is at least dataset-median")
        if summary.transaction_frequency_per_day <= self.benchmarks.metric("transaction_frequency_per_day").p50:
            score += 0.1
            reasons.append("activity pattern is not highly transactional")
        reason = self._join_reasons(reasons, "Age and balance profile support a stability-oriented savings discussion.")
        return self._recommendation(
            product_code="senior_citizen_plan",
            product_name="Senior Citizen Savings Plan",
            score=score,
            reason=reason,
            rm_pitch="Keep the pitch simple and trust-based, focusing on dependable savings behavior and service quality.",
            caution="The dataset does not include retirement goals, income needs, or existing term products.",
        )

    def _score_student_bundle(self, summary: AccountSummary) -> ProductRecommendation:
        score = 0.0
        reasons: list[str] = []
        if summary.customer_occupation == "Student":
            score += 0.45
            reasons.append("occupation explicitly indicates a student segment")
        if summary.channel_distribution["online"] >= 0.25:
            score += 0.1
            reasons.append("customer is at least moderately digital")
        if summary.average_account_balance <= self.benchmarks.metric("average_account_balance").p50:
            score += 0.1
            reasons.append("balance level aligns better with an entry-level conversation")
        reason = self._join_reasons(reasons, "The segment looks more suitable for an entry product than for a premium pitch.")
        return self._recommendation(
            product_code="student_starter_bundle",
            product_name="Student Starter Bundle",
            score=score,
            reason=reason,
            rm_pitch="Keep the conversation lightweight and practical, anchored on convenience and low-friction banking habits.",
            caution="The baseline does not know whether the customer already holds beginner-oriented products elsewhere.",
        )

    def _recommendation(
        self,
        *,
        product_code: str,
        product_name: str,
        score: float,
        reason: str,
        rm_pitch: str,
        caution: str,
    ) -> ProductRecommendation:
        score = round(min(score, 0.95), 4)
        if score >= 0.65:
            fit_label = "High fit"
        elif score >= 0.4:
            fit_label = "Medium fit"
        else:
            fit_label = "Low fit"
        return ProductRecommendation(
            product_code=product_code,
            product_name=product_name,
            score=score,
            fit_label=fit_label,
            reason=reason,
            rm_pitch=rm_pitch,
            caution=caution,
        )

    def _build_explanation(
        self,
        summary: AccountSummary,
        recommendations: list[ProductRecommendation],
        insights: list[str],
    ) -> str:
        top_product = recommendations[0]
        return (
            f"The baseline views {summary.account_id} as a {self._build_financial_profile(summary).lower()}. "
            f"It prioritizes {top_product.product_name} because {top_product.reason.lower()} "
            f"Across the summary, the strongest signals are: {insights[0].lower()} "
            f"{insights[1].lower()} The conclusion remains heuristic because no product labels, outcome history, "
            f"or learned customer segments are available in Phase 1."
        )

    def _build_rm_pitch(
        self,
        summary: AccountSummary,
        recommendations: list[ProductRecommendation],
    ) -> str:
        top_product = recommendations[0]
        return (
            f"Start with the customer's visible behavior: mention the {self._channel_label(summary)} usage pattern, "
            f"connect it to {top_product.product_name}, and keep the conversation anchored on observed account behavior "
            f"instead of making strong assumptions about life goals or external finances."
        )

    def _build_limitations(self, summary: AccountSummary) -> list[str]:
        limitations = [
            "This baseline is deterministic and prompt-shaped, not a trained statistical model.",
            "The dataset provides no true product labels, so recommendation fit cannot be measured against actual conversion.",
            "No merchant category, income, liabilities, or external holdings are available.",
        ]
        if summary.max_login_attempts >= 3:
            limitations.append(
                "Elevated login attempts add uncertainty because the baseline cannot separate friction from intent."
            )
        return limitations

    def _activity_label(self, summary: AccountSummary) -> str:
        benchmark = self.benchmarks.metric("total_transactions")
        if summary.total_transactions >= benchmark.p75:
            return "Highly active"
        if summary.total_transactions >= benchmark.p50:
            return "Moderately active"
        return "Lower-activity"

    def _balance_label(self, summary: AccountSummary) -> str:
        benchmark = self.benchmarks.metric("average_account_balance")
        if summary.average_account_balance >= benchmark.p75:
            return "upper-tier"
        if summary.average_account_balance >= benchmark.p50:
            return "mid-tier"
        return "developing"

    def _channel_label(self, summary: AccountSummary) -> str:
        online = summary.channel_distribution["online"]
        branch = summary.channel_distribution["branch"]
        atm = summary.channel_distribution["atm"]
        if online >= max(branch, atm) and online >= 0.4:
            return "digital-first"
        if branch >= max(online, atm):
            return "branch-oriented"
        if atm >= max(online, branch):
            return "ATM-heavy"
        return "mixed-channel"

    def _channel_sentence(self, summary: AccountSummary) -> str:
        distribution = summary.channel_distribution
        return (
            f"{round(distribution['online'] * 100, 1)}% online, "
            f"{round(distribution['branch'] * 100, 1)}% branch, and "
            f"{round(distribution['atm'] * 100, 1)}% ATM"
        )

    def _relative_band(self, value: float, metric_name: str) -> str:
        benchmark = self.benchmarks.metric(metric_name)
        if value >= benchmark.p75:
            return "above the 75th percentile"
        if value >= benchmark.p50:
            return "around or above the dataset median"
        if value <= benchmark.p25:
            return "in the lower quartile"
        return "between the lower and upper middle bands"

    def _join_reasons(self, reasons: list[str], fallback: str) -> str:
        if not reasons:
            return fallback
        if len(reasons) == 1:
            return f"The fit is driven by the fact that {reasons[0]}."
        return "The fit is driven by the fact that " + ", ".join(reasons[:-1]) + f", and {reasons[-1]}."
