from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AccountSummary:
    account_id: str
    total_transactions: int
    average_transaction_amount: float
    max_transaction_amount: float
    debit_count: int
    credit_count: int
    debit_credit_ratio: float | None
    channel_distribution: dict[str, float]
    average_account_balance: float
    balance_volatility: float
    average_login_attempts: float
    max_login_attempts: int
    average_transaction_duration: float
    transaction_frequency_per_day: float
    average_gap_hours: float
    first_transaction_date: str
    last_transaction_date: str
    customer_age: int
    customer_occupation: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkStats:
    p25: float
    p50: float
    p75: float
    avg: float
    max: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetBenchmarks:
    account_count: int
    transaction_count: int
    metrics: dict[str, BenchmarkStats]
    ignored_columns: tuple[str, ...]

    def metric(self, name: str) -> BenchmarkStats:
        return self.metrics[name]

    def to_dict(self) -> dict[str, object]:
        return {
            "account_count": self.account_count,
            "transaction_count": self.transaction_count,
            "ignored_columns": list(self.ignored_columns),
            "metrics": {
                key: value.to_dict()
                for key, value in self.metrics.items()
            },
        }


@dataclass(frozen=True)
class ProductRecommendation:
    product_code: str
    product_name: str
    score: float
    fit_label: str
    reason: str
    rm_pitch: str
    caution: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    auc_roc: float
    positive_rate: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ProxyScore:
    target_name: str
    probability: float
    predicted_positive: bool
    threshold: float
    definition: str
    metrics: ClassificationMetrics

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["metrics"] = self.metrics.to_dict()
        return payload


@dataclass(frozen=True)
class Phase1RecommendationResult:
    financial_profile: str
    insights: list[str]
    recommendations: list[ProductRecommendation]
    explanation: str
    rm_pitch_strategy: str
    prompt: str
    limitations: list[str]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["recommendations"] = [
            recommendation.to_dict()
            for recommendation in self.recommendations
        ]
        return payload


@dataclass(frozen=True)
class HybridPreview:
    status: str
    engineered_features: list[str]
    expected_benefits: list[str]
    next_step: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Phase2RecommendationResult:
    model_family: str
    proxy_scores: list[ProxyScore]
    engineered_features: dict[str, object]
    recommendations: list[ProductRecommendation]
    explanation: str
    rm_pitch_strategy: str
    limitations: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_family": self.model_family,
            "proxy_scores": [score.to_dict() for score in self.proxy_scores],
            "engineered_features": self.engineered_features,
            "recommendations": [
                recommendation.to_dict()
                for recommendation in self.recommendations
            ],
            "explanation": self.explanation,
            "rm_pitch_strategy": self.rm_pitch_strategy,
            "limitations": self.limitations,
        }


@dataclass(frozen=True)
class ExperimentRun:
    account_summary: AccountSummary
    dataset_benchmarks: DatasetBenchmarks
    phase1: Phase1RecommendationResult
    phase2: Phase2RecommendationResult

    def to_dict(self) -> dict[str, object]:
        return {
            "account_summary": self.account_summary.to_dict(),
            "dataset_benchmarks": self.dataset_benchmarks.to_dict(),
            "phase1": self.phase1.to_dict(),
            "phase2": self.phase2.to_dict(),
        }
