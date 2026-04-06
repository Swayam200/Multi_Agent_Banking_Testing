from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from statistics import mean

from vitbaih.domain.models import AccountSummary

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
KNOWN_CHANNELS = ("ATM", "Online", "Branch")


def _parse_timestamp(value: str) -> datetime:
    return datetime.strptime(value, DATE_FORMAT)


def _safe_mean(values: list[float]) -> float:
    return round(mean(values), 4) if values else 0.0


def _round_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def summarize_by_account(records: list[dict[str, str]]) -> list[AccountSummary]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        grouped[record["AccountID"]].append(record)

    summaries = [
        _summarize_account(account_id, account_records)
        for account_id, account_records in grouped.items()
    ]
    summaries.sort(key=lambda item: item.account_id)
    return summaries


def _summarize_account(account_id: str, records: list[dict[str, str]]) -> AccountSummary:
    sorted_records = sorted(records, key=lambda item: _parse_timestamp(item["TransactionDate"]))
    amounts = [float(item["TransactionAmount"]) for item in sorted_records]
    balances = [float(item["AccountBalance"]) for item in sorted_records]
    durations = [float(item["TransactionDuration"]) for item in sorted_records]
    login_attempts = [int(item["LoginAttempts"]) for item in sorted_records]
    debit_count = sum(1 for item in sorted_records if item["TransactionType"] == "Debit")
    credit_count = sum(1 for item in sorted_records if item["TransactionType"] == "Credit")
    transaction_dates = [_parse_timestamp(item["TransactionDate"]) for item in sorted_records]
    channel_counts = {
        channel: sum(1 for item in sorted_records if item["Channel"] == channel)
        for channel in KNOWN_CHANNELS
    }

    first_transaction = transaction_dates[0]
    last_transaction = transaction_dates[-1]
    active_days = max((last_transaction.date() - first_transaction.date()).days + 1, 1)
    average_gap_hours = _compute_average_gap_hours(transaction_dates)
    latest_record = sorted_records[-1]

    channel_distribution = {
        channel.lower(): round(count / len(sorted_records), 4)
        for channel, count in channel_counts.items()
    }

    return AccountSummary(
        account_id=account_id,
        total_transactions=len(sorted_records),
        average_transaction_amount=_safe_mean(amounts),
        max_transaction_amount=round(max(amounts), 4),
        debit_count=debit_count,
        credit_count=credit_count,
        debit_credit_ratio=_round_ratio(debit_count, credit_count),
        channel_distribution=channel_distribution,
        average_account_balance=_safe_mean(balances),
        balance_volatility=round(max(balances) - min(balances), 4),
        average_login_attempts=_safe_mean([float(value) for value in login_attempts]),
        max_login_attempts=max(login_attempts),
        average_transaction_duration=_safe_mean(durations),
        transaction_frequency_per_day=round(len(sorted_records) / active_days, 4),
        average_gap_hours=average_gap_hours,
        first_transaction_date=first_transaction.isoformat(sep=" "),
        last_transaction_date=last_transaction.isoformat(sep=" "),
        customer_age=int(latest_record["CustomerAge"]),
        customer_occupation=latest_record["CustomerOccupation"],
    )


def _compute_average_gap_hours(transaction_dates: list[datetime]) -> float:
    if len(transaction_dates) < 2:
        return 0.0

    gaps = [
        (current - previous).total_seconds() / 3600
        for previous, current in zip(transaction_dates, transaction_dates[1:])
    ]
    return _safe_mean(gaps)
