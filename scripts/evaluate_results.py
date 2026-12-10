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
    parser.add_argument("--batch-column", default=None)
    parser.add_argument("--sd-ddof", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()

    config = SDOHConfig()
    evaluator = SDOHEvaluator(config)

    pred_df = pd.read_csv(args.predictions, dtype={args.merge_key: str})
    gold_df = pd.read_csv(args.gold, dtype={args.merge_key: str})

    if args.batch_column:
        results = evaluator.evaluate_batches(pred_df, gold_df, merge_key=args.merge_key,
                                             batch_col=args.batch_column, ddof=args.sd_ddof)
    else:
        results = evaluator.evaluate(pred_df, gold_df, merge_key=args.merge_key)
    def clean(value):
        import math
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    results = clean(results)
    print(json.dumps(results, indent=2, allow_nan=False))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        print(f"\nSaved → {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

