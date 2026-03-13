#!/usr/bin/env python3
"""
Evaluate SDOH classification results against a gold standard.

Usage
-----
python scripts/evaluate_results.py \
    --predictions results/predictions.csv \
    --gold data/gold_standard.csv \
    --merge-key record_id
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Allow running as a script from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdoh_analysis import SDOHConfig, SDOHEvaluator


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SDOH predictions.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--merge-key", default="record_id")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    config = SDOHConfig()
    evaluator = SDOHEvaluator(config)

    pred_df = pd.read_csv(args.predictions)
    gold_df = pd.read_csv(args.gold)

    results = evaluator.evaluate(pred_df, gold_df, merge_key=args.merge_key)

    # Print summary
    print(f"\n{'Domain':<30} {'Accuracy':>10} {'Kappa':>10} {'F1 (wt)':>10}")
    print("-" * 65)
    for domain, m in results.items():
        print(f"{domain:<30} {m['accuracy']:>10.3f} {m['kappa']:>10.3f} "
              f"{m['weighted']['f1']:>10.3f}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"\nSaved → {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
