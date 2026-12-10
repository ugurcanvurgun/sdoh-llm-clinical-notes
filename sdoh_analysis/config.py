"""
Configuration module for SDOH analysis pipeline.

Reflects the two-phase validation study design:
  Phase 1 (Development): Batch 1 — 5 models compared, GPT-4.1 selected
  Phase 2 (Validation):  Batches 2-5 — GPT-4.1 independently validated

Models evaluated: GPT-4.1, GPT-o3, GPT-5, GPT-5-mini, GPT-4o-mini
Primary model:    GPT-4.1 (selected based on highest accuracy and balanced performance)
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Configuration for an individual LLM endpoint."""
    temperature: Optional[float] = None
    max_tokens: int = 4000
    supports_temperature: bool = True
    model_type: str = "standard"


MODEL_CONFIGS: Dict[str, ModelConfig] = {
    # Primary model — selected for validation
    "openai-gpt-4-1": ModelConfig(
        temperature=0.1, max_tokens=4000, model_type="standard"
    ),
    # Comparison models evaluated on Batch 1
    "openai-gpt-4o-mini-chat": ModelConfig(
        temperature=0.1, max_tokens=2000, model_type="mini"
    ),
    # Historical alias only: verify underlying o3/o3-mini identity in run records.
    "openai-o3-mini-chat": ModelConfig(
        max_tokens=4000, supports_temperature=False, model_type="reasoning"
    ),
    "openai-gpt-5": ModelConfig(
        max_tokens=4000, supports_temperature=False, model_type="reasoning"
    ),
    "openai-gpt-5-mini": ModelConfig(
        max_tokens=4000, supports_temperature=False, model_type="reasoning"
    ),
}


# ---------------------------------------------------------------------------
# Performance thresholds (Landis & Koch framework + study benchmarks)
# ---------------------------------------------------------------------------

PERFORMANCE_THRESHOLDS = {
    "study_benchmark": {"accuracy": 0.80, "kappa": 0.60},
}


# ---------------------------------------------------------------------------
# Batch structure
# ---------------------------------------------------------------------------

BATCH_STRUCTURE = {
    1: {"role": "development", "patients": 19, "notes": 191},
    2: {"role": "validation", "patients": 18, "notes": 211},
    3: {"role": "validation", "patients": 20, "notes": 266},
    4: {"role": "validation", "patients": 20, "notes": 233},
    5: {"role": "validation", "patients": 20, "notes": 250},
}


# ---------------------------------------------------------------------------
# Error taxonomy (clinician-validated, note and patient level)
# ---------------------------------------------------------------------------

NOTE_LEVEL_ERROR_TYPES = [
    "Incorrect Inference",
    "Missing Information",
    "Reasonable Disagreement",
    "Reference Standard Issue",
    "Ambiguous Documentation",
    "Hallucination",
]

PATIENT_LEVEL_ERROR_TYPES = NOTE_LEVEL_ERROR_TYPES + [
    "Conflicting Information Reconciliation",
]


# ---------------------------------------------------------------------------
# Main pipeline configuration
# ---------------------------------------------------------------------------

@dataclass
class SDOHConfig:
    """Central configuration for the SDOH analysis pipeline."""

    # ----- models --------------------------------------------------------
    models_to_test: List[str] = None
    primary_model: str = "openai-gpt-4-1"

    # ----- file paths (update for your environment) ----------------------
    input_csv: str = ""
    note_gold: str = ""
    patient_gold: str = ""
    output_base: str = ""

    # ----- batch data directory (local analysis) -------------------------
    data_dir: str = ""  # e.g. "data/batches"

    # ----- analysis parameters -------------------------------------------
    num_patients: Optional[int] = None  # None = all patients
    # Optional runtime overrides. None preserves endpoint-specific settings.
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    patient_max_tokens: Optional[int] = None
    model_configs: Optional[Dict[str, ModelConfig]] = None

    # ----- SDOH domains --------------------------------------------------
    sdoh_categories: List[str] = None
    category_mapping: Dict[str, str] = None

    # ----- valid labels per domain ---------------------------------------
    valid_labels: Dict[str, List[str]] = None

    # ----- default labels (when no evidence found) -----------------------
    default_labels: Dict[str, str] = None

    def __post_init__(self):
        if self.model_configs is None:
            self.model_configs = dict(MODEL_CONFIGS)
        if self.models_to_test is None:
            self.models_to_test = [
                "openai-gpt-4-1",
                "openai-o3-mini-chat",
                "openai-gpt-5",
                "openai-gpt-5-mini",
                "openai-gpt-4o-mini-chat",
            ]

        if self.sdoh_categories is None:
            self.sdoh_categories = [
                "Employment",
                "Financial_Toxicity",
                "Moderate_Severe_Distress",
                "Food_Insecurity",
                "Physical_Activity",
            ]

        if self.category_mapping is None:
            self.category_mapping = {
                "Employment": "Employment",
                "Financial_Toxicity": "Financial Toxicity",
                "Moderate_Severe_Distress": "Distress",
                "Food_Insecurity": "Food Insecurity",
                "Physical_Activity": "Physical Activity",
            }

        if self.valid_labels is None:
            self.valid_labels = {
                "Employment": [
                    "Employed",
                    "Unemployed/homemaker",
                    "Disability",
                    "Retired",
                    "Student",
                    "Other/Unknown",
                ],
                "Financial_Toxicity": ["Presence", "Absence"],
                "Moderate_Severe_Distress": ["Presence", "Absence"],
                "Food_Insecurity": ["Presence", "Absence"],
                "Physical_Activity": ["Active", "Inactive"],
            }

        if self.default_labels is None:
            self.default_labels = {
                "Employment": "Other/Unknown",
                "Financial_Toxicity": "Absence",
                "Moderate_Severe_Distress": "Absence",
                "Food_Insecurity": "Absence",
                "Physical_Activity": "Inactive",
            }

