from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vitbaih.data.loading import load_transactions
from vitbaih.domain.models import AccountSummary, DatasetBenchmarks, ExperimentRun
from vitbaih.features.account_summary import summarize_by_account
from vitbaih.features.benchmarks import build_dataset_benchmarks
from vitbaih.phase1.engine import Phase1BaselineEngine


@dataclass
class ExperimentContext:
    dataset_path: Path
    account_summaries: dict[str, AccountSummary]
    transaction_count: int
    ignored_columns: tuple[str, ...]
    benchmarks: DatasetBenchmarks
    phase2_engine: object

    def account_ids(self) -> list[str]:
        return sorted(self.account_summaries)

    def summary_for(self, account_id: str) -> AccountSummary:
        return self.account_summaries[account_id]

    def run_for_account(self, account_id: str) -> ExperimentRun:
        summary = self.summary_for(account_id)
        phase1 = Phase1BaselineEngine(self.benchmarks).evaluate(summary)
        phase2 = self.phase2_engine.evaluate(account_id, summary, self.benchmarks)
        return ExperimentRun(
            account_summary=summary,
            dataset_benchmarks=self.benchmarks,
            phase1=phase1,
            phase2=phase2,
        )


def load_experiment_context(dataset_path: str | Path) -> ExperimentContext:
    from vitbaih.phase2.engine import HybridRecommendationEngine

    path = Path(dataset_path)
    load_result = load_transactions(path)
    summaries = summarize_by_account(load_result.records)
    benchmarks = build_dataset_benchmarks(
        summaries,
        transaction_count=len(load_result.records),
        ignored_columns=load_result.ignored_columns,
    )
    return ExperimentContext(
        dataset_path=path,
        account_summaries={summary.account_id: summary for summary in summaries},
        transaction_count=len(load_result.records),
        ignored_columns=load_result.ignored_columns,
        benchmarks=benchmarks,
        phase2_engine=HybridRecommendationEngine.train(load_result.records),
    )
