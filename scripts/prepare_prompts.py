#!/usr/bin/env python3
"""
List or preview the SDOH prompts stored in prompts/sdoh_prompts.json.

Usage
-----
python scripts/prepare_prompts.py            # list domain names
python scripts/prepare_prompts.py --preview  # show full prompt text
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Print full prompt text")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    prompt_file = repo_root / "prompts" / "sdoh_prompts.json"

    with prompt_file.open("r", encoding="utf-8") as f:
        prompts = json.load(f)

    print(f"Loaded {len(prompts)} prompts from {prompt_file}\n")
    for name, text in prompts.items():
        if args.preview:
            print(f"=== {name} ===")
            print(text)
            print()
        else:
            print(f"  {name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

