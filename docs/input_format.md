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
