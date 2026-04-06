from __future__ import annotations

import importlib.util
import unittest

from vitbaih.data.schema import inspect_columns
from vitbaih.features.benchmarks import build_dataset_benchmarks
from vitbaih.features.account_summary import summarize_by_account
from vitbaih.phase1.engine import Phase1BaselineEngine


class SchemaInspectionTests(unittest.TestCase):
    def test_extra_columns_are_ignored_but_required_schema_stays_valid(self) -> None:
        inspection = inspect_columns(
            [
                "TransactionID",
                "AccountID",
                "TransactionAmount",
                "TransactionDate",
                "TransactionType",
                "MerchantID",
                "Channel",
                "DeviceID",
                "IP Address",
                "PreviousTransactionDate",
                "TransactionDuration",
                "CustomerAge",
                "CustomerOccupation",
                "LoginAttempts",
                "AccountBalance",
                "Location",
            ]
        )

        self.assertTrue(inspection.is_valid)
        self.assertEqual(inspection.ignored_columns, ("Location",))


class AccountSummaryTests(unittest.TestCase):
    def test_account_summary_uses_allowed_fields(self) -> None:
        summaries = summarize_by_account(
            [
                {
                    "TransactionID": "T1",
                    "AccountID": "AC1",
                    "TransactionAmount": "100.0",
                    "TransactionDate": "2024-01-01 10:00:00",
                    "TransactionType": "Debit",
                    "MerchantID": "M1",
                    "Channel": "ATM",
                    "DeviceID": "D1",
                    "IP Address": "1.1.1.1",
                    "PreviousTransactionDate": "2024-01-01 09:00:00",
                    "TransactionDuration": "30",
                    "CustomerAge": "35",
                    "CustomerOccupation": "Engineer",
                    "LoginAttempts": "1",
                    "AccountBalance": "900.0",
                },
                {
                    "TransactionID": "T2",
                    "AccountID": "AC1",
                    "TransactionAmount": "50.0",
                    "TransactionDate": "2024-01-02 10:00:00",
                    "TransactionType": "Credit",
                    "MerchantID": "M2",
                    "Channel": "Online",
                    "DeviceID": "D2",
                    "IP Address": "1.1.1.2",
                    "PreviousTransactionDate": "2024-01-01 10:00:00",
                    "TransactionDuration": "60",
                    "CustomerAge": "35",
                    "CustomerOccupation": "Engineer",
                    "LoginAttempts": "2",
                    "AccountBalance": "950.0",
                },
            ]
        )

        self.assertEqual(len(summaries), 1)
        summary = summaries[0]
        self.assertEqual(summary.account_id, "AC1")
        self.assertEqual(summary.total_transactions, 2)
        self.assertEqual(summary.average_transaction_amount, 75.0)
        self.assertEqual(summary.debit_credit_ratio, 1.0)
        self.assertEqual(summary.channel_distribution["atm"], 0.5)
        self.assertEqual(summary.channel_distribution["online"], 0.5)
        self.assertEqual(summary.transaction_frequency_per_day, 1.0)

        benchmarks = build_dataset_benchmarks(summaries, transaction_count=2)
        baseline = Phase1BaselineEngine(benchmarks).evaluate(summary)

        self.assertEqual(len(baseline.recommendations), 3)
        self.assertTrue(baseline.prompt.startswith("You are a banking relationship manager assistant."))


@unittest.skipUnless(importlib.util.find_spec("catboost") is not None, "catboost not installed")
class Phase2HybridTests(unittest.TestCase):
    def test_hybrid_engine_returns_probabilities_and_ranked_products(self) -> None:
        from vitbaih.phase2.engine import HybridRecommendationEngine

        records = [
            {
                "TransactionID": f"T{index}",
                "AccountID": f"AC{index:02d}",
                "TransactionAmount": str(100 + index * 20),
                "TransactionDate": f"2024-01-{(index % 9) + 1:02d} 10:00:00",
                "TransactionType": "Debit" if index % 3 else "Credit",
                "MerchantID": f"M{index % 4}",
                "Channel": ["ATM", "Online", "Branch"][index % 3],
                "DeviceID": f"D{index % 5}",
                "IP Address": f"1.1.1.{index}",
                "PreviousTransactionDate": f"2024-01-{(index % 9) + 1:02d} 09:00:00",
                "TransactionDuration": str(30 + index),
                "CustomerAge": str(22 + index),
                "CustomerOccupation": ["Student", "Engineer", "Doctor"][index % 3],
                "LoginAttempts": str(1 if index % 4 else 2),
                "AccountBalance": str(1500 + index * 250),
            }
            for index in range(1, 21)
        ]

        summaries = summarize_by_account(records)
        benchmarks = build_dataset_benchmarks(summaries, transaction_count=len(records))
        summary = summaries[0]
        engine = HybridRecommendationEngine.train(records)
        result = engine.evaluate(summary.account_id, summary, benchmarks)

        self.assertEqual(len(result.proxy_scores), 3)
        self.assertEqual(len(result.recommendations), 3)
        for score in result.proxy_scores:
            self.assertGreaterEqual(score.probability, 0.0)
            self.assertLessEqual(score.probability, 1.0)


if __name__ == "__main__":
    unittest.main()
