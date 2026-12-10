# Extraction of Social Determinants of Health From Patient-Reported and Clinician-Documented Measures Using Large Language Models: Algorithm Development and Validation

This repository accompanies the paper published in **JMIR Medical Informatics** on **November 30, 2026**.

> Huang A, Vurgun U, Thompson A, Kuo P, Ye M, Batugo A, Smith AM, Xia C, Mowery D, Ky B. Extraction of Social Determinants of Health From Patient-Reported and Clinician-Documented Measures Using Large Language Models: Algorithm Development and Validation. *JMIR Med Inform*. 2026;14:e99147. doi:[10.2196/99147](https://doi.org/10.2196/99147).

Anran Huang and Ugurcan Vurgun are co-first authors. Danielle Mowery and Bonnie Ky are co-senior authors.

[Read the paper](https://medinform.jmir.org/2026/1/e99147) | [PDF](https://medinform.jmir.org/2026/1/e99147/PDF)

The repository provides prompt templates, analysis modules, evaluation code, and workflow documentation. The clinical dataset is not public. Reproducing the published results requires access to the study data and the original inference configuration.

---

## Important note on inference infrastructure

The published study used **Penn Medicine Microsoft Azure Databricks Model Serving endpoints** within the institution's secure, HIPAA-compliant environment. Endpoint names in the code are deployment-specific identifiers.

The code also includes an optional OpenAI-client backend (`backend="openai"`) for researchers who wish to use the OpenAI API directly with their own non-PHI data. This was **not** the backend used for any results reported in the manuscript.

---

## Repository contents

```
sdoh-llm-clinical-notes/
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore
│
├── tests/                            # Offline regression tests
├── requirements-tested.txt           # Tested analysis package versions
├── CHANGELOG.md
│
├── prompts/
│   └── sdoh_prompts.json              # Prompt templates for all 5 SDOH domains
│
├── sdoh_analysis/                     # Core Python package
│   ├── __init__.py
│   ├── config.py                      # Models, domains, thresholds, batch structure
│   ├── prompts.py                     # Prompt loading and templating
│   ├── processor.py                   # LLM inference (Databricks + OpenAI backends)
│   ├── evaluator.py                   # Metrics, IAA, McNemar, error analysis, doc vs reported
│   └── visualizer.py                  # Publication-quality figure generation
│
├── scripts/
│   ├── run_sdoh_inference.py          # CLI script: run inference on a CSV of notes
│   ├── parse_predictions.py           # Parse raw responses into domain columns
│   ├── evaluate_results.py            # CLI script: evaluate predictions vs gold standard
│   └── prepare_prompts.py             # CLI script: list or preview prompt templates
│
├── docs/
│   ├── study_design.md                # Summary of the two-phase study methodology
│   ├── input_format.md                # Expected CSV format for notes and gold standard
│   └── adaptation_notes.md            # Guide for adapting to your own data
│
└── examples/
    └── example_usage.py               # Demonstrates the package API (no data needed)
```

---

## Study overview

We developed and validated an LLM-based framework for extracting five SDOH domains from unstructured EHR clinical notes at both the individual note level and the patient level.

### SDOH domains

| Domain | Categories |
|---|---|
| Employment | Employed, Unemployed/homemaker, Disability, Retired, Student, Other/Unknown |
| Financial Toxicity | Presence, Absence |
| Moderate/Severe Distress | Presence, Absence |
| Food Insecurity | Presence, Absence |
| Physical Activity | Active, Inactive |

The final dataset contained **97 patients and 1,151 notes**. Of 100 sampled patients, three had no qualifying notes. All three cohorts came from one health system. Notes were selected from the year before and after questionnaire completion.

### Two-phase design

- **Phase 1 (Development):** Batch 1 (19 patients, 191 notes) — five models compared; GPT-4.1 selected
- **Phase 2 (Validation):** Batches 2--5 (78 patients, 960 notes) — GPT-4.1 evaluated on held-out internal validation batches

### Models evaluated (Batch 1, via Penn Medicine Databricks)

| Model | Note-level accuracy | Kappa |
|---|---|---|
| GPT-4.1 | 0.94 | 0.78 |
| GPT-o3 | 0.93 | 0.71 |
| GPT-5-mini | 0.92 | 0.72 |
| GPT-5 | 0.92 | 0.64 |
| GPT-4o-mini | 0.91 | 0.71 |

### Key validation results (GPT-4.1, Batches 2--5)

- Note-level accuracy: 0.94 +/- 0.01 (mean +/- SD across batches)
- Patient-level accuracy: 0.88 +/- 0.04
- 284 note-level mismatches across 4,800 classifications and 45 patient-level mismatches across 390 classifications were clinician-reviewed
- Mean note-level kappa: 0.70; mean patient-level kappa: 0.69
- Incorrect inference: 164/284 note-level mismatches (57.7%) and 22/45 patient-level mismatches (48.9%)
- Clinician-documented vs patient-reported SDOH agreement: kappa 0.17--0.52; agreement rates 58.8%--78.4%

Accuracy was measured against human annotations of clinical documentation, not patient questionnaires. Accuracy means and SDs were calculated across validation batches. Overall kappa was the mean of the five domain-specific values. Mismatches included reasonable disagreements and reference-standard issues, as well as model errors.

For patient-level inference, notes were concatenated in source-data row order with `===== NEW NOTE =====` delimiters. The model assigned one label per domain from the combined text; labels were not determined by majority vote.

Financial toxicity and food insecurity were often patient-reported but absent from clinical documentation. Performance also varied by domain. Few positive food-insecurity examples limited interpretation of its high accuracy. The study was retrospective and used one health system; external and prospective validation remain needed.

See `docs/study_design.md` for full details.

---

## Installation

```bash
git clone https://github.com/ugurcanvurgun/sdoh-llm-clinical-notes.git
cd sdoh-llm-clinical-notes
pip install -r requirements.txt
```

For Databricks Model Serving (as used in the study):
```bash
pip install "mlflow>=2.0.0"
```

For direct OpenAI API use (optional, not used in the study):
```bash
pip install --upgrade openai
```

---

## Usage

### 1. Inspect prompts

```bash
python scripts/prepare_prompts.py --preview
```

### 2. Run inference

```bash
# Dry run (generates filled prompts, no API call)
python scripts/run_sdoh_inference.py \
    --input data/notes.csv \
    --output results/output.csv \
    --domain Employment

# With Databricks backend (requires Databricks environment)
# See sdoh_analysis/processor.py for SDOHProcessor(config, backend="databricks")
```

The command above writes filled prompts to an `output` column. It does not produce classification labels. The CLI's `--use-api` option uses the direct OpenAI backend; it does not select Databricks. Use `SDOHProcessor(config, backend="databricks")` for Databricks inference.

### 3. Parse model responses and evaluate

After live inference, convert the raw output to domain columns. Do not use dry-run prompts as predictions.

```bash
python scripts/parse_predictions.py --input results/output.csv --output results/predictions.csv
```

For several domains, pass multiple raw files after `--input`. All files must be from the same model. Parsing failures remain explicit and evaluation rejects them.

```bash
python scripts/evaluate_results.py \
    --predictions results/predictions.csv \
    --gold data/gold_standard.csv \
    --merge-key record_id
```

The evaluator requires a wide prediction CSV with `record_id` and domain columns such as `Employment` and `Financial_Toxicity`. Gold-standard columns use display names such as `Employment` and `Financial Toxicity`. The inference CLI's raw `output` column must be parsed and reshaped before evaluation. `SDOHProcessor.process_notes()` returns the wide prediction format.

For a study-style summary, supply all five domains and a `batch` column in the reference CSV:

```bash
python scripts/evaluate_results.py --predictions results/predictions.csv \
    --gold data/gold_standard.csv --batch-column batch --sd-ddof 0 \
    --output results/validation_summary.json
```

Undefined kappas are exported as JSON `null`. The SD convention is explicit; verify it against original analysis records before comparing rounded published SDs.

### 4. Programmatic use

```python
from sdoh_analysis import SDOHConfig, SDOHEvaluator, load_prompts

config = SDOHConfig()
evaluator = SDOHEvaluator(config)

# See examples/example_usage.py for a complete walkthrough
```

---

## Prompt engineering approach

Each prompt follows a four-component structure refined through iterative error analysis:

1. **Role statement** -- establishes the model as a medical text analyst specialising in SDOH
2. **Task instruction** -- specifies the extraction target and output format
3. **Domain-specific rules** -- inclusion/exclusion criteria condensed from the annotation guideline
4. **Output format** -- requires both a classification label and a supporting rationale

The final prompts are transcribed from the published appendix in `prompts/sdoh_prompts.json`. See [prompt provenance](docs/prompt_provenance.md). Details of the iterative refinement process are described in the Methods section of the manuscript and in `docs/adaptation_notes.md`.

---

## Evaluation metrics

- **Accuracy** -- proportion of correct classifications
- **Cohen's kappa** -- agreement beyond chance (Landis and Koch framework)
- **Weighted F1** -- harmonic mean of precision and recall, weighted by class support
- **Per-class precision, recall, F1** -- for rare-category assessment
- **McNemar's test** -- statistical comparison of paired model predictions

### Study performance thresholds

The published Methods defined performance thresholds as **accuracy >= 0.80** and **Cohen's kappa >= 0.60**. These benchmarks do not establish readiness for clinical deployment.

The code reports `meets_study_benchmark`, `below_study_benchmark`, or `undefined`. None is a clinical deployment decision.

---

## Error taxonomy

All validation errors were clinician-reviewed and categorised into the following mutually exclusive types:

**Note-level (6 types):**
1. Incorrect Inference -- model misinterpretation of available evidence
2. Missing Information -- model failure to recognise key information
3. Reasonable Disagreement -- both labels defensible given the note content
4. Reference Standard Issue -- model prediction more consistent with note content than annotation
5. Ambiguous Documentation -- conflicting or unclear information in the note
6. Hallucination -- prediction based on fabricated information not present in the note

**Patient-level (additional type):**
7. Conflicting Information Reconciliation -- failure to reconcile contradictory SDOH across encounters

---

## Software

- Python 3.9
- scikit-learn 1.6.1, pandas 2.3.3, matplotlib 3.9.4, seaborn 0.13.2, scipy
- LLM inference: Databricks Model Serving on the Penn Medicine Databricks platform, temperature 0.1 (where supported in the published study)

---

## Citation

```bibtex
@article{huang_vurgun_2026_sdoh_llm,
  title   = {Extraction of Social Determinants of Health From Patient-Reported and Clinician-Documented Measures Using Large Language Models: Algorithm Development and Validation},
  author  = {Huang, Anran and Vurgun, Ugurcan and Thompson, Anthony and
             Kuo, Patty and Ye, Maxwell and Batugo, Ashley and
             Smith, Amanda M and Xia, Congying and Mowery, Danielle and
             Ky, Bonnie},
  journal = {JMIR Medical Informatics},
  year    = {2026},
  volume  = {14},
  pages   = {e99147},
  doi     = {10.2196/99147},
  url     = {https://medinform.jmir.org/2026/1/e99147}
}
```

---

## Data availability

Clinical notes, patient questionnaires, and patient-level study data are not publicly available because they contain protected health information and are subject to institutional sharing restrictions.

## Reproducibility and verification

The published numbers and final appendix prompts have been updated. Confirmed code defects have been corrected and covered by synthetic regression tests. See [CHANGELOG.md](CHANGELOG.md) and [verification notes](docs/verification_notes.md).

The original Databricks model identity, historical token settings, and SD convention still require original run records. This package does not claim to reproduce the clinical results without those records and the protected dataset.

Run the offline checks from the repository root:

```bash
python -m unittest discover -s tests -v
python examples/example_usage.py
```

`requirements-tested.txt` pins the six analysis packages used for these checks with Python 3.10.12. It is a tested analysis baseline, not the original study environment or a complete transitive lockfile. Live model endpoints were not called.

## License

Code: MIT License. See [LICENSE](LICENSE). Published prompt text: CC BY 4.0; see [attribution](docs/prompt_provenance.md).

---

## Acknowledgements

We thank the Penn Data and Analytics Center of Excellence (PennDnA) for computing support. Funding was provided by the National Heart, Lung, and Blood Institute (K24HL167127 and R01HL118018; Bonnie Ky) and the American Heart Association Strategically Focused Research Network in Cardio-Oncology Disparities (869105 and 849569; Bonnie Ky).

