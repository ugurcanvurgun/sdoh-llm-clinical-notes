# Adapting this framework to your own data

This repository provides the prompts, analysis code, and evaluation pipeline
used in the companion manuscript.  Because the underlying study involved
protected health information, **no clinical data are included**.

Below are recommendations for adapting the workflow to a new dataset.

## 1. Prepare your data

- De-identify all clinical notes using an appropriate algorithm (e.g. PHIlter).
- Construct a CSV with `record_id` and `note_text` columns
  (see `docs/input_format.md`).
- Apply note-selection filters appropriate for your institution.  Our study
  filtered by provider type, care setting, note type, clinical specialty, and
  minimum length (≥400 characters).

## 2. Review and customise prompts

The prompts in `prompts/sdoh_prompts.json` were iteratively refined through
three rounds of error analysis on our development set.  You may need to adjust:

- **Domain definitions** — align category boundaries with your annotation
  guideline and patient population.
- **Inclusion / exclusion rules** — the rules in each prompt encode
  domain-specific clinical decisions (e.g. financial toxicity requires an
  explicit healthcare-cost connection).
- **Output format** — the expected `CATEGORY:` / `RATIONALE:` format is parsed
  by `sdoh_analysis/processor.py`.  Changing the format requires updating the
  regular expressions in `parse_response`.

## 3. Choose a model and backend

The study evaluated five models via Databricks Model Serving:

| Endpoint name | Display name | Notes |
|---|---|---|
| `openai-gpt-4-1` | GPT-4.1 | Selected primary model |
| `openai-o3-mini-chat` | GPT-o3 | Reasoning model (no temperature) |
| `openai-gpt-5` | GPT-5 | No temperature support |
| `openai-gpt-5-mini` | GPT-5-mini | No temperature support |
| `openai-gpt-4o-mini-chat` | GPT-4o-mini | Cost-effective option |

For non-Databricks environments, the processor also supports the OpenAI Python
client directly (set `backend="openai"` and export `OPENAI_API_KEY`).

## 4. Run inference

```bash
# Standalone script (one domain at a time)
python scripts/run_sdoh_inference.py \
    --input data/notes.csv \
    --output results/employment.csv \
    --domain Employment \
    --use-api --model gpt-4.1
```

Or use the Python package programmatically — see `examples/example_usage.py`.

## 5. Evaluate

```bash
python scripts/evaluate_results.py \
    --predictions results/predictions.csv \
    --gold data/gold_standard.csv
```

## 6. Iterate

Our development process used an iterative human-in-the-loop approach:

1. Run inference on a development batch.
2. Extract errors and review model rationales.
3. Refine prompts **and** the annotation guideline where the model's reasoning
   was clinically defensible.
4. Re-run and repeat until performance plateaus.

This cycle is described in detail in the Methods section of the manuscript.
