from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FeatureArtifacts:
    feature_frame: pd.DataFrame
    global_last_transaction: pd.Timestamp


def build_feature_frame(records: list[dict[str, str]]) -> FeatureArtifacts:
    frame = pd.DataFrame.from_records(records)
    frame["TransactionAmount"] = frame["TransactionAmount"].astype(float)
    frame["TransactionDate"] = pd.to_datetime(frame["TransactionDate"])
    frame["PreviousTransactionDate"] = pd.to_datetime(frame["PreviousTransactionDate"])
    frame["TransactionDuration"] = frame["TransactionDuration"].astype(float)
    frame["LoginAttempts"] = frame["LoginAttempts"].astype(int)
    frame["AccountBalance"] = frame["AccountBalance"].astype(float)
    frame["CustomerAge"] = frame["CustomerAge"].astype(int)

    global_last_transaction = frame["TransactionDate"].max()
    rows: list[dict[str, object]] = []

    for account_id, group in frame.groupby("AccountID", sort=True):
        ordered = group.sort_values("TransactionDate")
        gaps = ordered["TransactionDate"].diff().dt.total_seconds().div(3600).dropna()
        transaction_count = len(ordered)
        debit_count = int((ordered["TransactionType"] == "Debit").sum())
        credit_count = int((ordered["TransactionType"] == "Credit").sum())
        average_balance = float(ordered["AccountBalance"].mean())
        balance_volatility = float(ordered["AccountBalance"].max() - ordered["AccountBalance"].min())
        active_days = max(
            int((ordered["TransactionDate"].max().date() - ordered["TransactionDate"].min().date()).days + 1),
            1,
        )
        rows.append(
            {
                "account_id": account_id,
                "transaction_count": transaction_count,
                "mean_transaction_amount": round(float(ordered["TransactionAmount"].mean()), 4),
                "max_transaction_amount": round(float(ordered["TransactionAmount"].max()), 4),
                "min_transaction_amount": round(float(ordered["TransactionAmount"].min()), 4),
                "debit_ratio": round(debit_count / transaction_count, 4),
                "credit_ratio": round(credit_count / transaction_count, 4),
                "debit_credit_ratio_numeric": round(debit_count / max(credit_count, 1), 4),
                "average_gap_hours": round(float(gaps.mean()) if not gaps.empty else 0.0, 4),
                "recency_gap_hours": round(
                    float((global_last_transaction - ordered["TransactionDate"].max()).total_seconds() / 3600),
                    4,
                ),
                "atm_share": round(float((ordered["Channel"] == "ATM").mean()), 4),
                "online_share": round(float((ordered["Channel"] == "Online").mean()), 4),
                "branch_share": round(float((ordered["Channel"] == "Branch").mean()), 4),
                "average_login_attempts": round(float(ordered["LoginAttempts"].mean()), 4),
                "max_login_attempts": int(ordered["LoginAttempts"].max()),
                "average_transaction_duration": round(float(ordered["TransactionDuration"].mean()), 4),
                "max_transaction_duration": round(float(ordered["TransactionDuration"].max()), 4),
                "average_balance": round(average_balance, 4),
                "max_balance": round(float(ordered["AccountBalance"].max()), 4),
                "min_balance": round(float(ordered["AccountBalance"].min()), 4),
                "balance_volatility": round(balance_volatility, 4),
                "balance_stability_ratio": round(average_balance / max(balance_volatility, 1.0), 4),
                "unique_merchants": int(ordered["MerchantID"].nunique()),
                "unique_devices": int(ordered["DeviceID"].nunique()),
                "unique_ips": int(ordered["IP Address"].nunique()),
                "transaction_frequency_per_day": round(transaction_count / active_days, 4),
                "active_days": active_days,
                "customer_age": int(ordered["CustomerAge"].iloc[-1]),
                "customer_occupation": str(ordered["CustomerOccupation"].iloc[-1]),
            }
        )

    feature_frame = pd.DataFrame(rows).set_index("account_id").sort_index()
    return FeatureArtifacts(
        feature_frame=feature_frame,
        global_last_transaction=global_last_transaction,
    )
