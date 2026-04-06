from __future__ import annotations

from vitbaih.domain.models import AccountSummary, DatasetBenchmarks
from vitbaih.phase1.catalog import PRODUCT_CATALOG


def build_phase1_prompt(
    summary: AccountSummary,
    benchmarks: DatasetBenchmarks,
) -> str:
    product_lines = "\n".join(
        f"- {product['name']}: {product['description']}"
        for product in PRODUCT_CATALOG
    )
    return f"""You are a banking relationship manager assistant.

Use only the provided account summary and dataset benchmarks.
Do not invent hidden labels, merchant categories, or external customer history.

Dataset context:
- Accounts in dataset: {benchmarks.account_count}
- Transactions in dataset: {benchmarks.transaction_count}
- Ignored source columns: {", ".join(benchmarks.ignored_columns) or "None"}

Account summary:
- AccountID: {summary.account_id}
- CustomerAge: {summary.customer_age}
- CustomerOccupation: {summary.customer_occupation}
- TotalTransactions: {summary.total_transactions}
- AverageTransactionAmount: {summary.average_transaction_amount}
- MaxTransactionAmount: {summary.max_transaction_amount}
- DebitCount: {summary.debit_count}
- CreditCount: {summary.credit_count}
- DebitCreditRatio: {summary.debit_credit_ratio}
- AverageAccountBalance: {summary.average_account_balance}
- BalanceVolatility: {summary.balance_volatility}
- AverageLoginAttempts: {summary.average_login_attempts}
- MaxLoginAttempts: {summary.max_login_attempts}
- AverageTransactionDuration: {summary.average_transaction_duration}
- TransactionFrequencyPerDay: {summary.transaction_frequency_per_day}
- AverageGapHours: {summary.average_gap_hours}
- ChannelDistribution: {summary.channel_distribution}

Reference benchmarks:
- Median average balance: {benchmarks.metric("average_account_balance").p50}
- 75th percentile average balance: {benchmarks.metric("average_account_balance").p75}
- Median transaction count: {benchmarks.metric("total_transactions").p50}
- 75th percentile transaction amount: {benchmarks.metric("average_transaction_amount").p75}

Available product catalog:
{product_lines}

Return:
1. financial profile
2. 3-5 behavioral insights
3. top 3 product recommendations
4. explanation grounded only in the summary
5. a short RM pitch strategy
6. explicit caveats where confidence is limited
"""
