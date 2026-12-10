# Study design summary

This document summarises the study methodology described in the companion
manuscript.

## Objective

Develop and validate an LLM-based NLP framework for extracting five social
determinants of health (SDOH) from EHR clinical notes at both the note level
and the patient level, with comprehensive error analysis and comparison against
patient-reported measures.

## SDOH domains

| Domain | Categories |
|---|---|
| Employment | Employed, Unemployed/homemaker, Disability, Retired, Student, Other/Unknown |
| Financial Toxicity | Presence, Absence |
| Moderate/Severe Distress | Presence, Absence |
| Food Insecurity | Presence, Absence |
| Physical Activity | Active, Inactive |

## Study cohorts

100 patients from three prospective cardio-oncology cohorts at the University
of Pennsylvania (97 patients in the final analysis after excluding 3 with no
qualifying notes):

- CCT — Penn Cardiotoxicity of Cancer Therapy (breast cancer)
- CCT2 — Mechanisms, Predictors, and Social Determinants of Cardiotoxicity in
  Breast Cancer
- PCT — Cardiotoxicity of Prostate Cancer Therapy

## Two-phase design

| Phase | Batches | Patients | Notes | Purpose |
|---|---|---|---|---|
| Development | 1 | 19 | 191 | Prompt engineering, model comparison |
| Validation | 2–5 | 78 | 960 | Independent validation of GPT-4.1 |
| **Total** | **1–5** | **97** | **1,151** | |

## Model selection

Five models were compared on Batch 1:

| Model | Note accuracy | κ | McNemar vs GPT-4.1 |
|---|---|---|---|
| **GPT-4.1** | **0.94** | **0.78** | — |
| GPT-o3 | 0.93 | 0.71 | p = 0.26 |
| GPT-5-mini | 0.92 | 0.72 | p = 0.005 |
| GPT-5 | 0.92 | 0.64 | p = 0.006 |
| GPT-4o-mini | 0.91 | 0.71 | p < 0.001 |

GPT-4.1 was selected based on highest accuracy, strong kappa across all
domains, and balanced performance.

## Key results (GPT-4.1 validation, Batches 2–5)

- Note-level accuracy: 0.94 ± 0.01 (mean ± SD across batches)
- Note-level kappa: 0.70
- Patient-level accuracy: 0.88 ± 0.04
- Patient-level kappa: 0.69

## Error analysis

284 note-level errors and 45 patient-level errors were clinician-validated.
Error taxonomy:

1. Incorrect Inference (57.7% note / 48.9% patient)
2. Missing Information (15.5% / 24.4%)
3. Reasonable Disagreement (10.2% / 4.4%)
4. Reference Standard Issue (8.5% / 11.1%)
5. Ambiguous Documentation (6.3% / 2.2%)
6. Hallucination (1.8% / 4.4%)
7. Conflicting Information Reconciliation (patient-level only, 4.4%)

## Documented vs reported SDOH

Agreement between clinician-documented and patient-reported SDOH (κ = 0.17–0.52)
revealed that the two sources capture partially overlapping but distinct
information, with systematic under-documentation of financial toxicity and food
insecurity, and over-documentation of distress.

## Performance thresholds

| Level | Accuracy | Kappa |
|---|---|---|
| Study benchmark | ≥ 0.80 | ≥ 0.60 |

These thresholds do not establish readiness for clinical deployment.

Kappa interpretation follows Landis & Koch (1977).

## Software

Python 3.9, scikit-learn 1.6.1, pandas 2.3.3, matplotlib 3.9.4, seaborn 0.13.2.
LLM inference via Databricks Model Serving, temperature 0.1 (where supported).


Source: [Published paper](https://medinform.jmir.org/2026/1/e99147), Tables 3–5. Validation is internal to one health system.
