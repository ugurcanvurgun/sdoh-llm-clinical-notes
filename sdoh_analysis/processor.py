"""
Core SDOH processing module.

Handles LLM inference for SDOH classification at both the note level and the
patient level.  Supports Databricks Model Serving endpoints and the OpenAI
Python client.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import MODEL_CONFIGS, SDOHConfig
from dataclasses import replace
from .prompts import fill_prompt, load_prompts


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

_CAT_RE = re.compile(r"CATEGORY:\s*(.+?)(?:\n|$)")
_RAT_RE = re.compile(r"RATIONALE:\s*(.+)", re.DOTALL)


def parse_response(response_text: str, domain: str, config: SDOHConfig) -> tuple:
    """Extract (prediction, rationale) from model output text."""
    cat_match = _CAT_RE.search(response_text)
    rat_match = _RAT_RE.search(response_text)

    if cat_match and rat_match:
        prediction = cat_match.group(1).strip()
        rationale = rat_match.group(1).strip()
        if prediction in config.valid_labels.get(domain, []):
            return prediction, rationale

    return None, "Failed to parse response"


# ---------------------------------------------------------------------------
# Processor class
# ---------------------------------------------------------------------------

class SDOHProcessor:
    """Classify SDOH domains from clinical notes via an LLM endpoint."""

    def __init__(self, config: SDOHConfig, *, backend: str = "databricks"):
        """
        Parameters
        ----------
        config : SDOHConfig
        backend : str
            ``"databricks"`` for Databricks Model Serving or ``"openai"``
            for the OpenAI Python client.
        """
        self.config = config
        self.backend = backend
        self.prompts = load_prompts()

        if backend == "databricks":
            import mlflow.deployments as mlfd
            self.client = mlfd.get_deploy_client("databricks")
        elif backend == "openai":
            from openai import OpenAI
            import os
            self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        else:
            raise ValueError(f"Unknown backend: {backend}")

    # ------------------------------------------------------------------
    # Single-note classification
    # ------------------------------------------------------------------

    def classify_note(self, note_text: str, model: str, *, patient_level: bool = False) -> Dict[str, Any]:
        """Classify all SDOH domains for a single note (or concatenated notes).

        Returns
        -------
        dict with keys ``predictions`` (domain → label) and
        ``rationales`` (domain_rationale → text).
        """
        if not isinstance(note_text, str) or not note_text.strip():
            return self._defaults()

        aliases = {"gpt-4.1": "openai-gpt-4-1", "gpt-4o-mini": "openai-gpt-4o-mini-chat",
                   "gpt-5": "openai-gpt-5", "gpt-5-mini": "openai-gpt-5-mini"}
        key = model if model in self.config.model_configs else aliases.get(model)
        if key not in self.config.model_configs:
            raise ValueError("Unknown model; provide an explicit config.model_configs entry")
        model_cfg = replace(self.config.model_configs[key])
        if self.config.temperature is not None:
            model_cfg.temperature = self.config.temperature
        limit = (self.config.patient_max_tokens if patient_level and
                 self.config.patient_max_tokens is not None else self.config.max_tokens)
        if limit is not None:
            model_cfg.max_tokens = limit
        predictions: Dict[str, str] = {}
        rationales: Dict[str, str] = {}
        statuses = {}

        for domain in self.config.sdoh_categories:
            try:
                prompt = fill_prompt(domain, note_text.strip(), self.prompts)
                response_text = self._call_model(prompt, model, model_cfg)
                pred, rat = parse_response(response_text, domain, self.config)
                statuses[f"{domain}_status"] = "ok" if pred is not None else "parse_error"
                predictions[domain] = pred
                rationales[f"{domain}_rationale"] = rat
            except Exception as exc:  # noqa: BLE001
                statuses[f"{domain}_status"] = "api_error"
                predictions[domain] = None
                rationales[f"{domain}_rationale"] = "Error in processing"

        return {"predictions": predictions, "rationales": rationales, "statuses": statuses}

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_notes(self, df: pd.DataFrame, model: str) -> pd.DataFrame:
        """Classify every note in *df* and return a results DataFrame."""
        rows: List[Dict[str, Any]] = []
        for idx, row in df.iterrows():
            text = str(row.get("note_text", "")) if pd.notnull(row.get("note_text")) else ""
            out = self.classify_note(text, model)
            entry = {"record_id": row.get("record_id", row.get("note_id", idx))}
            entry.update(out["predictions"])
            entry.update(out["rationales"])
            entry.update(out["statuses"])
            rows.append(entry)
            if len(rows) % 25 == 0:
                print(f"  Processed {len(rows)} notes …")
        return pd.DataFrame(rows)

    def process_patient_level(self, df: pd.DataFrame, model: str,
                              id_col: str = "csn") -> pd.DataFrame:
        """Concatenate notes per patient and classify at the patient level.

        Notes for the same patient are joined with ``===== NEW NOTE =====``
        delimiters so the model can reconcile contradictions across encounters.
        """
        if id_col not in df or df[id_col].isna().any():
            raise ValueError("Patient identifier must exist and be nonmissing")
        rows: List[Dict[str, Any]] = []
        for pid in df[id_col].unique():
            patient_notes = df[df[id_col] == pid]
            combined = "\n\n===== NEW NOTE =====\n\n".join(
                patient_notes["note_text"].dropna().astype(str).loc[
                    lambda values: values.str.strip().ne("")]
            )
            out = self.classify_note(combined, model, patient_level=True)
            entry = {
                id_col: pid,
                "note_count": len(patient_notes),
                "combined_length": len(combined),
            }
            entry.update(out["predictions"])
            entry.update(out["rationales"])
            entry.update(out["statuses"])
            rows.append(entry)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_model(self, prompt: str, model: str, model_cfg) -> str:
        """Send a prompt to the LLM and return the response text."""
        if self.backend == "databricks":
            data: Dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": model_cfg.max_tokens,
            }
            if model_cfg.supports_temperature and model_cfg.temperature is not None:
                data["temperature"] = model_cfg.temperature
            resp = self.client.predict(endpoint=model, inputs=data)
            return resp["choices"][0]["message"]["content"].strip()

        # OpenAI backend
        kwargs: Dict[str, Any] = {"model": model, "input": prompt,
                                  "max_output_tokens": model_cfg.max_tokens}
        if model_cfg.supports_temperature and model_cfg.temperature is not None:
            kwargs["temperature"] = model_cfg.temperature
        resp = self.client.responses.create(**kwargs)
        return resp.output_text.strip()

    def _defaults(self) -> Dict[str, Any]:
        preds = {k: None for k in self.config.sdoh_categories}
        rats = {f"{k}_rationale": "No input text" for k in preds}
        statuses = {f"{k}_status": "empty_input" for k in preds}
        return {"predictions": preds, "rationales": rats, "statuses": statuses}
