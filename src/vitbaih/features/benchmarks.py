from __future__ import annotations

from statistics import mean

from vitbaih.domain.models import AccountSummary, BenchmarkStats, DatasetBenchmarks

BENCHMARK_FIELDS = (
    "total_transactions",
    "average_transaction_amount",
    "average_account_balance",
    "transaction_frequency_per_day",
    "average_login_attempts",
    "balance_volatility",
    "customer_age",
)


def build_dataset_benchmarks(
    summaries: list[AccountSummary],
    *,
    transaction_count: int,
    ignored_columns: tuple[str, ...] = (),
) -> DatasetBenchmarks:
    metrics = {
        field: _build_stats([float(getattr(summary, field)) for summary in summaries])
        for field in BENCHMARK_FIELDS
    }
    return DatasetBenchmarks(
        account_count=len(summaries),
        transaction_count=transaction_count,
        metrics=metrics,
        ignored_columns=ignored_columns,
    )


def _build_stats(values: list[float]) -> BenchmarkStats:
    ordered = sorted(values)
    return BenchmarkStats(
        p25=_percentile(ordered, 0.25),
        p50=_percentile(ordered, 0.50),
        p75=_percentile(ordered, 0.75),
        avg=round(mean(ordered), 4),
        max=round(ordered[-1], 4),
    )


def _percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    index = min(int((len(values) - 1) * ratio), len(values) - 1)
    return round(values[index], 4)
