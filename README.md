# Large Language Models to Define Social Determinants of Health from Patient-Reported vs. Clinician-Documented Measures

This repository is the methods and code companion for the manuscript:

> Huang A\*, Vurgun U\*, Thompson A, Kuo P, Ye M, Batugo A, Smith AM, Xia C, Mowery D\*\*, Ky B\*\*. *Large Language Models to Define Social Determinants of Health from Patient-Reported vs. Clinician-Documented Measures.* University of Pennsylvania, 2026.

The repository contains the reusable prompt templates, modular analysis pipeline, evaluation code, and documentation needed to reproduce or adapt the study workflow. **No clinical data, intermediate outputs, figures, or manuscript results are included** because the underlying study involved protected health information.

---

## Important note on inference infrastructure

All LLM inference in this study was performed through **Databricks Model Serving endpoints on the Penn Medicine Databricks platform** — a HIPAA-compliant, institutionally managed environment. Clinical notes were **not** sent to external OpenAI APIs. The model endpoint names (e.g. `openai-gpt-4-1`) refer to Databricks-hosted serving endpoints that route to OpenAI models within the Penn Medicine Azure environment.

The code also includes an optional OpenAI-client backend (`backend="openai"`) for researchers who wish to use the OpenAI API directly with their own non-PHI data. This was **not** the backend used for any results reported in the manuscript.

---

## Repository contents

```
SDOH-LLM-analysis-main/
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore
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

### Two-phase design

- **Phase 1 (Development):** Batch 1 (19 patients, 191 notes) — five models compared; GPT-4.1 selected
- **Phase 2 (Validation):** Batches 2--5 (78 patients, 962 notes) — GPT-4.1 independently validated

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
- 284 note-level errors and 56 patient-level errors clinician-validated
- Documented vs reported SDOH agreement: kappa 0.17--0.52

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
pip install mlflow>=2.0.0
```

For direct OpenAI API use (optional, not used in the study):
```bash
pip install openai>=1.0.0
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

### 3. Evaluate results

```bash
python scripts/evaluate_results.py \
    --predictions results/output.csv \
    --gold data/gold_standard.csv \
    --merge-key record_id
```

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

The final prompts are stored in `prompts/sdoh_prompts.json`. Details of the iterative refinement process are described in the Methods section of the manuscript and in `docs/adaptation_notes.md`.

---

## Evaluation metrics

- **Accuracy** -- proportion of correct classifications
- **Cohen's kappa** -- agreement beyond chance (Landis and Koch framework)
- **Weighted F1** -- harmonic mean of precision and recall, weighted by class support
- **Per-class precision, recall, F1** -- for rare-category assessment
- **McNemar's test** -- statistical comparison of paired model predictions

### Performance thresholds

| Level | Accuracy | Kappa |
|---|---|---|
| Clinical deployment | >= 0.90 | >= 0.80 |
| Research-acceptable | >= 0.80 | >= 0.60 |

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
- LLM inference: Databricks Model Serving on the Penn Medicine Databricks platform, temperature 0.1 (where supported)

---

## Citation

```bibtex
@article{huang_vurgun_2026_sdoh_llm,
  title   = {Large Language Models to Define Social Determinants of Health
             from Patient-Reported vs. Clinician-Documented Measures},
  author  = {Huang, Anran and Vurgun, Ugurcan and Thompson, Anthony and
             Kuo, Patty and Ye, Maxwell and Batugo, Ashley and
             Smith, Amanda M. and Xia, Congying and Mowery, Danielle and
             Ky, Bonnie},
  year    = {2026},
  institution = {University of Pennsylvania}
}
```

---

## License

MIT License. See [LICENSE](LICENSE).

---

## Acknowledgements

We thank the Penn Data and Analytics Center of Excellence (PennDnA) for computing support and the National Heart, Lung, and Blood Institute for research funding (K24-HL167127-01A1).
