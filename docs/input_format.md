# Expected input format

The inference scripts and the `SDOHProcessor` class expect a **CSV file** with
at least the following columns:

| Column | Type | Description |
|---|---|---|
| `record_id` | string | Unique identifier for each clinical note |
| `note_text` | string | Full text of the de-identified clinical note |

Optional columns that are used when available:

| Column | Description |
|---|---|
| `csn` | Patient-level identifier (used by `process_patient_level`) |
| `note_id` | Alternative note-level identifier |

## Gold standard file

For evaluation with `scripts/evaluate_results.py`, a separate gold-standard CSV
is required with at least `record_id` and one column per SDOH domain using the
display names:

| Column | Example values |
|---|---|
| `Employment` | Employed, Retired, Other/Unknown, … |
| `Financial Toxicity` | Presence, Absence |
| `Distress` | Presence, Absence |
| `Food Insecurity` | Presence, Absence |
| `Physical Activity` | Active, Inactive |

## Notes

- All clinical notes must be **de-identified** before use.
- Notes should contain sufficient narrative content (≥400 characters recommended)
  to allow meaningful SDOH extraction.
- For patient-level prediction, the processor concatenates all notes sharing the
  same `csn`, separated by `===== NEW NOTE =====` delimiters.


## Prediction file

The evaluator expects `record_id` plus one or more of:
`Employment`, `Financial_Toxicity`, `Moderate_Severe_Distress`,
`Food_Insecurity`, `Physical_Activity`. Labels must be from the configured
category sets. Optional `<domain>_status` columns must contain `ok`.
All supplied domains require corresponding reference columns.

The inference CLI writes long-format raw responses. Run
`scripts/parse_predictions.py` to parse and reshape them before evaluation.
Dry runs have `status=dry_run` and cannot be evaluated as model predictions.

IDs must be unique and nonmissing in each evaluation file. Prediction and
reference ID sets must match. Evaluation rejects invalid/missing labels,
failed inference statuses, duplicate IDs and unmatched records.

For patient-level evaluation use the real patient identifier as `--merge-key`.
The name `csn` is a configurable repository convention; ensure the chosen
column identifies patients, not encounters. Notes retain input row order.
Missing or empty note text is not converted into a valid negative label.

## Batch summary

Use `--batch-column batch` with all five domains and reference batch IDs 2–5.
Other batches in the input are excluded from the validation summary. Metrics
are calculated per batch, then averaged with equal batch weights. Overall
accuracy is summarized across batch-average accuracies; overall kappa across
domain-average kappas. Undefined kappas are omitted and their counts reported.
Zero kappas remain included. This handles the Table 3 food-insecurity case:
a batch with no positive reference cases and false positives has kappa 0;
a perfectly negative-only batch has undefined kappa. Undefined values are
written as JSON null. `--sd-ddof` is explicit (default 0); confirm the original
SD convention before claiming exact numerical reproduction.
