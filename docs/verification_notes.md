# Verification and remaining historical questions

Base repository snapshot: e8491b26642b7b1234b757b3385e157730ed52de.

Confirmed corrections include published counts, errors, benchmarks, exact final
appendix prompts, strict evaluation, explicit inference failure statuses,
McNemar compatibility, batch summaries and visualization scales.

## Original run records still needed

- Model identity: `openai-o3-mini-chat` remains as a historical endpoint alias.
  The paper names GPT-o3. The alias is not renamed to a guessed model ID and
  plots no longer silently label it GPT-o3. Verify model/version/deployment dates.
- Token budget: legacy endpoint defaults remain 4,000 for GPT-4.1. The paper's
  patient-level context-length analysis mentions 8,192 requested output tokens.
  The processor now accepts a separate patient_max_tokens override. Do not set
  a value globally and claim it was used historically without run records.
- SD convention: the paper does not specify ddof. Batch summaries expose it
  explicitly (0 by default); confirm the original convention.
- Original environment: requirements-tested.txt describes local offline testing,
  not the historical analysis environment. No live API calls or patient-data
  analyses were run. Restoring final prompts does not establish identical outputs.

## Changed failure semantics

Technical failures return missing predictions and explicit statuses. They are
not mapped to default negative categories. Evaluation rejects them rather than
silently dropping them. A new analysis must state how failed runs were retried
or otherwise handled; do not retroactively change published denominators.

## Scope

Synthetic regression tests validate software behavior. They do not validate
clinical accuracy or establish that the original study scripts had these bugs.
See TEST_RESULTS.txt for executed checks. Before exact reproduction, verify the
above records and use the authorized original dataset.
