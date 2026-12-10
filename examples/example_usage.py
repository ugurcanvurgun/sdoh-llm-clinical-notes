#!/usr/bin/env python3
"""
Example: using the sdoh_analysis package programmatically.

This script demonstrates the main workflows without requiring real clinical
data or API credentials.
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdoh_analysis import (
    SDOHConfig,
    SDOHEvaluator,
    SDOHVisualizer,
    load_prompts,
    fill_prompt,
    PERFORMANCE_THRESHOLDS,
    BATCH_STRUCTURE,
)


def main():
    # ----------------------------------------------------------------
    # 1. Load and inspect prompts
    # ----------------------------------------------------------------
    prompts = load_prompts()
    print(f"Loaded {len(prompts)} SDOH prompt templates:")
    for name in prompts:
        print(f"  - {name}")

    # Preview a filled prompt (no API call)
    sample_note = "Patient is a 72-year-old retired teacher. No acute distress."
    filled = fill_prompt("Employment", sample_note, prompts)
    print(f"\n--- Filled Employment prompt (first 200 chars) ---")
    print(filled[:200], "…\n")

    # ----------------------------------------------------------------
    # 2. Configuration overview
    # ----------------------------------------------------------------
    config = SDOHConfig()
    print("SDOH domains:", config.sdoh_categories)
    print("Models to test:", config.models_to_test)
    print("Primary model:", config.primary_model)
    print()

    # ----------------------------------------------------------------
    # 3. Evaluation example (with synthetic data)
    # ----------------------------------------------------------------
    import pandas as pd

    # Synthetic predictions and gold standard
    pred_df = pd.DataFrame({
        "record_id": ["n1", "n2", "n3", "n4"],
        "Employment": ["Retired", "Employed", "Retired", "Other/Unknown"],
        "Financial_Toxicity": ["Absence", "Absence", "Presence", "Absence"],
    })
    gold_df = pd.DataFrame({
        "record_id": ["n1", "n2", "n3", "n4"],
        "Employment": ["Retired", "Employed", "Disability", "Other/Unknown"],
        "Financial Toxicity": ["Absence", "Presence", "Presence", "Absence"],
    })

    evaluator = SDOHEvaluator(config)
    results = evaluator.evaluate(pred_df, gold_df, merge_key="record_id")

    print("Evaluation results (synthetic):")
    for domain, m in results.items():
        status = evaluator.check_thresholds(m["accuracy"], m["kappa"])
        print(f"  {domain}: acc={m['accuracy']:.2f}  κ={m['kappa']:.2f}  → {status}")

    # ----------------------------------------------------------------
    # 4. Threshold reference
    # ----------------------------------------------------------------
    print(f"\nPerformance thresholds: {PERFORMANCE_THRESHOLDS}")
    print(f"Batch structure: {BATCH_STRUCTURE}")


if __name__ == "__main__":
    main()

