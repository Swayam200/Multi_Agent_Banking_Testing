from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vitbaih.data.loading import load_transactions
from vitbaih.features.account_summary import summarize_by_account


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate account-level summaries for the LLM-only Phase 1 baseline."
    )
    parser.add_argument(
        "--input",
        default="dataset/bank_transactions_data_2.csv",
        help="Path to the source transaction CSV.",
    )
    parser.add_argument(
        "--account-id",
        action="append",
        default=[],
        help="Optional account id filter. Repeat the flag to request multiple accounts.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of summaries to print when no account filter is provided.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_result = load_transactions(args.input)
    summaries = summarize_by_account(load_result.records)

    if args.account_id:
        requested_ids = set(args.account_id)
        summaries = [item for item in summaries if item["account_id"] in requested_ids]
    else:
        summaries = summaries[: args.limit]

    payload = {
        "input_path": args.input,
        "ignored_columns": list(load_result.ignored_columns),
        "summary_count": len(summaries),
        "summaries": [summary.to_dict() for summary in summaries],
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
