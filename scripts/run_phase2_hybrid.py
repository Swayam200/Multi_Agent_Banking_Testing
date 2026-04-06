from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vitbaih.experiment import load_experiment_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full Phase 1 vs Phase 2 comparison for one account."
    )
    parser.add_argument(
        "--input",
        default="dataset/bank_transactions_data_2.csv",
        help="Path to the source transaction CSV.",
    )
    parser.add_argument(
        "--account-id",
        required=True,
        help="Account identifier to evaluate.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    context = load_experiment_context(args.input)
    result = context.run_for_account(args.account_id)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
