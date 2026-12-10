# Adapting this framework to your own data

This repository provides the published final prompts and an updated reusable
analysis pipeline. Historical inference settings still require verification.  Because the underlying study involved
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

The prompts in `prompts/sdoh_prompts.json` are transcribed from the final
prompts in Multimedia Appendix 1. See `docs/prompt_provenance.md`.  You may need to adjust:

- **Domain definitions** — align category boundaries with your annotation
  guideline and patient population.
- **Inclusion / exclusion rules** — the rules in each prompt encode
  domain-specific clinical decisions (e.g. financial toxicity requires an
  explicit healthcare-cost connection).
- **Output format** — the expected `CATEGORY:` / `RATIONALE:` format is parsed
  by `sdoh_analysis/processor.py`.  Changing the format requires updating the
  regular expressions in `parse_response`.

## 3. Choose a model and backend

The paper evaluated five models via Databricks Model Serving. The repository
contains the following endpoint aliases; they are not portable model IDs:

| Endpoint name | Display name | Notes |
|---|---|---|
| `openai-gpt-4-1` | GPT-4.1 | Selected primary model |
| `openai-o3-mini-chat` | Unverified historical endpoint | Check deployment records; paper names GPT-o3 |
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
    --use-api --model gpt-4.1 --temperature 0.1 --max-output-tokens 4000
```

Or use the Python package programmatically — see `examples/example_usage.py`.

The token limit above is an explicit example setting, not a verified historical
run setting. The CLI uses direct OpenAI calls. For Databricks, instantiate
`SDOHProcessor(config, backend="databricks")` in the configured institution environment.
Set `config.max_tokens` for a runtime override and `config.patient_max_tokens`
for a separate patient-level limit. Temperature overrides apply only to supported
models. Unknown models require an explicit `config.model_configs` entry.
Do not infer o3 versus o3-mini from an endpoint alias.

## 5. Parse and evaluate

```bash
python scripts/parse_predictions.py --input results/employment.csv --output results/predictions.csv
```

The parser preserves errors as missing predictions with status columns. Resolve
failures before evaluation. Do not substitute Absence or Inactive for failures.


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

