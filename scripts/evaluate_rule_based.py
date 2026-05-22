"""Evaluate the offline rule-based analyzer against processed dataset samples."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import load_clause_examples  # noqa: E402
from src.llm_agent import analyze_contract  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate rule-based analyzer on Kaggle clauses.")
    parser.add_argument("--limit", type=int, default=300, help="Maximum examples to evaluate.")
    args = parser.parse_args()

    examples = load_clause_examples()[: args.limit]
    total = 0
    exact = 0
    confusion: Counter[tuple[str, str]] = Counter()

    for example in examples:
        result = analyze_contract(example.text, preferred_engine="Rules")
        predicted = result.overall_risk
        expected = example.risk_level
        confusion[(expected, predicted)] += 1
        exact += int(predicted == expected)
        total += 1

    accuracy = exact / total if total else 0
    print(f"evaluated: {total}")
    print(f"exact accuracy: {accuracy:.2%}")
    print("confusion matrix (expected -> predicted):")
    for (expected, predicted), count in sorted(confusion.items()):
        print(f"  {expected:6s} -> {predicted:6s}: {count}")


if __name__ == "__main__":
    main()
