from __future__ import annotations

from dataclasses import dataclass
import hashlib

import pandas as pd
from catboost import CatBoostClassifier

from vitbaih.domain.models import (
    AccountSummary,
    ClassificationMetrics,
    DatasetBenchmarks,
    Phase2RecommendationResult,
    ProxyScore,
)
from vitbaih.phase2.features import build_feature_frame
from vitbaih.phase2.metrics import compute_classification_metrics
from vitbaih.phase2.proxy_targets import (
    ProxyTargetArtifacts,
    ProxyTargetMetadata,
    build_proxy_targets,
)
from vitbaih.phase2.ranking import rank_phase2_products

FEATURE_COLUMNS = [
    "transaction_count",
    "mean_transaction_amount",
    "max_transaction_amount",
    "min_transaction_amount",
    "debit_ratio",
    "credit_ratio",
    "debit_credit_ratio_numeric",
    "average_gap_hours",
    "recency_gap_hours",
    "atm_share",
    "online_share",
    "branch_share",
    "average_login_attempts",
    "max_login_attempts",
    "average_transaction_duration",
    "max_transaction_duration",
    "average_balance",
    "max_balance",
    "min_balance",
    "balance_volatility",
    "balance_stability_ratio",
    "unique_merchants",
    "unique_devices",
    "unique_ips",
    "transaction_frequency_per_day",
    "active_days",
    "customer_age",
    "customer_occupation",
]
CAT_FEATURES = ["customer_occupation"]


@dataclass
class HybridRecommendationEngine:
    feature_frame: pd.DataFrame
    target_artifacts: ProxyTargetArtifacts
    models: dict[str, CatBoostClassifier]
    evaluation_metrics: dict[str, ClassificationMetrics]

    @classmethod
    def train(cls, records: list[dict[str, str]]) -> HybridRecommendationEngine:
        feature_artifacts = build_feature_frame(records)
        feature_frame = feature_artifacts.feature_frame
        target_artifacts = build_proxy_targets(feature_frame)

        train_ids, test_ids = _train_test_ids(feature_frame.index.tolist(), target_artifacts.target_frame)
        models: dict[str, CatBoostClassifier] = {}
        metrics: dict[str, ClassificationMetrics] = {}

        for target_name in target_artifacts.target_frame.columns:
            y = target_artifacts.target_frame[target_name]
            train_x = feature_frame.loc[train_ids, FEATURE_COLUMNS]
            test_x = feature_frame.loc[test_ids, FEATURE_COLUMNS]
            train_y = y.loc[train_ids]
            test_y = y.loc[test_ids]

            eval_model = _new_model()
            eval_model.fit(train_x, train_y, cat_features=CAT_FEATURES, verbose=False)
            probabilities = pd.Series(
                eval_model.predict_proba(test_x)[:, 1],
                index=test_x.index,
            )
            metrics[target_name] = compute_classification_metrics(test_y, probabilities)

            final_model = _new_model()
            final_model.fit(feature_frame[FEATURE_COLUMNS], y, cat_features=CAT_FEATURES, verbose=False)
            models[target_name] = final_model

        return cls(
            feature_frame=feature_frame,
            target_artifacts=target_artifacts,
            models=models,
            evaluation_metrics=metrics,
        )

    def evaluate(
        self,
        account_id: str,
        summary: AccountSummary,
        benchmarks: DatasetBenchmarks,
    ) -> Phase2RecommendationResult:
        feature_row = self.feature_frame.loc[account_id]
        feature_input = self.feature_frame.loc[[account_id], FEATURE_COLUMNS]

        proxy_probabilities = {
            target_name: round(float(model.predict_proba(feature_input)[0, 1]), 4)
            for target_name, model in self.models.items()
        }
        proxy_scores = [
            self._proxy_score(target_name, probability)
            for target_name, probability in proxy_probabilities.items()
        ]
        recommendations = rank_phase2_products(
            summary,
            feature_row.to_dict(),
            proxy_probabilities,
            benchmarks,
        )
        explanation = self._build_explanation(summary, proxy_scores, recommendations)
        rm_pitch_strategy = self._build_rm_pitch(summary, recommendations, proxy_scores)
        engineered_features = self._feature_snapshot(feature_row)
        limitations = self._build_limitations()
        return Phase2RecommendationResult(
            model_family="CatBoost proxy ensemble + ranking + explanation layer",
            proxy_scores=proxy_scores,
            engineered_features=engineered_features,
            recommendations=recommendations,
            explanation=explanation,
            rm_pitch_strategy=rm_pitch_strategy,
            limitations=limitations,
        )

    def _proxy_score(self, target_name: str, probability: float) -> ProxyScore:
        metadata = self.target_artifacts.metadata[target_name]
        return ProxyScore(
            target_name=target_name,
            probability=probability,
            predicted_positive=probability >= 0.5,
            threshold=metadata.threshold,
            definition=metadata.definition,
            metrics=self.evaluation_metrics[target_name],
        )

    def _feature_snapshot(self, row: pd.Series) -> dict[str, object]:
        return {
            "transaction_count": int(row["transaction_count"]),
            "mean_transaction_amount": round(float(row["mean_transaction_amount"]), 4),
            "average_balance": round(float(row["average_balance"]), 4),
            "online_share": round(float(row["online_share"]), 4),
            "balance_volatility": round(float(row["balance_volatility"]), 4),
            "average_gap_hours": round(float(row["average_gap_hours"]), 4),
            "average_login_attempts": round(float(row["average_login_attempts"]), 4),
            "customer_age": int(row["customer_age"]),
            "customer_occupation": str(row["customer_occupation"]),
        }

    def _build_explanation(
        self,
        summary: AccountSummary,
        proxy_scores: list[ProxyScore],
        recommendations,
    ) -> str:
        top_product = recommendations[0]
        ordered_scores = sorted(proxy_scores, key=lambda item: item.probability, reverse=True)
        strongest = ordered_scores[0]
        supporting = [score for score in ordered_scores[1:] if score.probability >= 0.25]
        if supporting:
            support_text = ", ".join(
                f"{score.target_name.replace('_', ' ')}={score.probability:.2f}"
                for score in supporting
            )
            signal_text = (
                f"the strongest evidence in {strongest.target_name.replace('_', ' ')}={strongest.probability:.2f}, "
                f"supported by {support_text}"
            )
        else:
            signal_text = (
                f"a dominant signal in {strongest.target_name.replace('_', ' ')}={strongest.probability:.2f} "
                "while the other proxy signals remain weaker"
            )
        return (
            f"The hybrid pipeline ranks {top_product.product_name} first for {summary.account_id} because the CatBoost proxy models "
            f"see {signal_text}. The ranking layer then combines those learned probabilities with product "
            f"eligibility rules and account-level signals, producing a more stable recommendation than the Phase 1 narrative-only baseline."
        )

    def _build_rm_pitch(
        self,
        summary: AccountSummary,
        recommendations,
        proxy_scores: list[ProxyScore],
    ) -> str:
        top_product = recommendations[0]
        best_proxy = max(proxy_scores, key=lambda item: item.probability)
        return (
            f"Start with the model-backed signal that this account looks strongest on {best_proxy.target_name.replace('_', ' ')} "
            f"({best_proxy.probability:.2f} probability), then connect that to {top_product.product_name} in simple RM language."
        )

    def _build_limitations(self) -> list[str]:
        return [
            "Phase 2 improves consistency, but the supervised labels are still proxy targets derived from available features.",
            "Evaluation metrics reflect proxy-target prediction quality, not real product conversion or customer acceptance.",
            "The ranking layer still uses explicit product eligibility logic because no true product label history exists in the source data.",
        ]


def _new_model() -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        allow_writing_files=False,
    )


def _train_test_ids(account_ids: list[str], target_frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    train_ids: set[str] = set()
    test_ids: set[str] = set()
    for target_name in target_frame.columns:
        positives = target_frame.index[target_frame[target_name] == 1].tolist()
        negatives = target_frame.index[target_frame[target_name] == 0].tolist()
        positives = _shuffled(positives, salt=len(target_name))
        negatives = _shuffled(negatives, salt=len(target_name) * 2)
        positive_cut = max(1, int(len(positives) * 0.2))
        negative_cut = max(1, int(len(negatives) * 0.2))
        test_ids.update(positives[:positive_cut])
        test_ids.update(negatives[:negative_cut])
    train_ids.update(account_ids)
    train_ids.difference_update(test_ids)
    return sorted(train_ids), sorted(test_ids)


def _shuffled(values: list[str], *, salt: int) -> list[str]:
    ordered = values[:]
    ordered.sort(
        key=lambda value: hashlib.sha1(f"{value}|{salt}|42".encode("utf-8")).hexdigest()
    )
    return ordered
