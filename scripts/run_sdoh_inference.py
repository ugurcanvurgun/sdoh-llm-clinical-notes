#!/usr/bin/env python3
"""
Run prompt-based SDOH inference on a CSV of clinical notes.

Usage examples
--------------
# Dry-run — write filled prompts (no API call)
python scripts/run_sdoh_inference.py \
    --input data/notes.csv --output results/employment.csv \
    --domain Employment

# Live inference via OpenAI
python scripts/run_sdoh_inference.py \
    --input data/notes.csv --output results/employment.csv \
    --domain Employment --use-api --model gpt-4.1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run prompt-based SDOH inference on a CSV file of notes."
    )
    p.add_argument("--input", required=True, help="Path to input CSV (must have record_id, note_text)")
    p.add_argument("--output", required=True, help="Path to output CSV")
    p.add_argument("--domain", required=True,
                   help="SDOH domain key (Employment, Financial_Toxicity, "
                        "Moderate_Severe_Distress, Food_Insecurity, Physical_Activity)")
    p.add_argument("--use-api", action="store_true", help="Call OpenAI API (requires OPENAI_API_KEY)")
    p.add_argument("--model", default="gpt-4.1", help="Model name for API inference")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-output-tokens", type=int, default=None)
    return p


def load_prompts(repo_root: Path) -> dict:
    with (repo_root / "prompts" / "sdoh_prompts.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def read_input(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    required = {"record_id", "note_text"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if len({r["record_id"] for r in rows}) != len(rows) or any(not r["record_id"] for r in rows):
        raise ValueError("record_id must be nonempty and unique")
    return rows


def call_openai(prompt: str, model: str, temperature=None, max_output_tokens=None) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("pip install openai") from exc
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=key)
    kwargs = {"model": model, "input": prompt}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens
    resp = client.responses.create(**kwargs)
    return resp.output_text.strip()


def main() -> int:
    args = build_parser().parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    prompts = load_prompts(repo_root)

    if args.domain not in prompts:
        raise ValueError(f"Unknown domain: {args.domain}. Available: {sorted(prompts)}")

    rows = read_input(Path(args.input))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    template = prompts[args.domain]
    results = []
    for i, row in enumerate(rows):
        prompt = template.format(text=row["note_text"])
        output = call_openai(prompt, args.model, args.temperature, args.max_output_tokens) if args.use_api else prompt
        results.append({
            "record_id": row["record_id"],
            "domain": args.domain,
            "model": args.model,
            "output": output,
            "status": "ok" if args.use_api else "dry_run",
        })
        if (i + 1) % 25 == 0:
            print(f"  Processed {i + 1}/{len(rows)} …")

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["record_id", "domain", "model", "output", "status"])
        writer.writeheader()
        writer.writerows(results)

    print(f"Wrote {len(results)} rows → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

