#!/usr/bin/env python3
"""Convert one or more raw inference CSVs into a wide, evaluable prediction CSV."""
import argparse
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdoh_analysis import SDOHConfig
from sdoh_analysis.processor import parse_response

def convert(frames):
    raw = pd.concat(frames, ignore_index=True)
    required = {"record_id", "domain", "output"}
    if not required.issubset(raw.columns) or raw.empty:
        raise ValueError("Need nonempty raw data with record_id, domain, output")
    if raw.record_id.isna().any() or raw.domain.isna().any():
        raise ValueError("Missing record ID or domain")
    if raw.duplicated(["record_id", "domain"]).any():
        raise ValueError("Duplicate record/domain pairs; separate different model runs")
    if "model" in raw and raw.model.nunique() > 1:
        raise ValueError("Do not mix models in one evaluation")
    config = SDOHConfig()
    records = {}
    for _, row in raw.iterrows():
        domain = row.domain
        if domain not in config.valid_labels:
            raise ValueError(f"Unknown domain: {domain}")
        if "status" in raw and row.get("status") != "ok":
            label, rationale = None, "Raw record is not a successful inference"
        else:
            label, rationale = parse_response(str(row.output), domain, config)
        record = records.setdefault(row.record_id, {"record_id": row.record_id})
        record[domain] = label
        record[f"{domain}_rationale"] = rationale
        record[f"{domain}_status"] = "ok" if label is not None else "parse_error"
    return pd.DataFrame(records.values())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = convert([pd.read_csv(f, dtype={"record_id": str}) for f in args.input])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result)} records; failures remain explicit in status columns")

if __name__ == "__main__":
    main()
