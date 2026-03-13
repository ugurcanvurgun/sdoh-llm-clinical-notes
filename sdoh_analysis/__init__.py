"""
sdoh_analysis — Modular pipeline for Social Determinants of Health
classification from clinical notes using Large Language Models.

Companion code for:
  Huang, Vurgun et al. "Large Language Models to Define Social
  Determinants of Health from Patient-Reported vs. Clinician-Documented
  Measures"
"""

from .config import (
    BATCH_STRUCTURE,
    MODEL_CONFIGS,
    NOTE_LEVEL_ERROR_TYPES,
    PATIENT_LEVEL_ERROR_TYPES,
    PERFORMANCE_THRESHOLDS,
    ModelConfig,
    SDOHConfig,
)
from .evaluator import SDOHEvaluator
from .prompts import fill_prompt, get_prompt, load_prompts
from .processor import SDOHProcessor
from .visualizer import SDOHVisualizer

__version__ = "2.0.0"
__all__ = [
    "BATCH_STRUCTURE",
    "MODEL_CONFIGS",
    "ModelConfig",
    "NOTE_LEVEL_ERROR_TYPES",
    "PATIENT_LEVEL_ERROR_TYPES",
    "PERFORMANCE_THRESHOLDS",
    "SDOHConfig",
    "SDOHEvaluator",
    "SDOHProcessor",
    "SDOHVisualizer",
    "fill_prompt",
    "get_prompt",
    "load_prompts",
]
