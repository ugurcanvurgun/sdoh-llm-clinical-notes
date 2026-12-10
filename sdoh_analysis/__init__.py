"""
sdoh_analysis — Modular pipeline for Social Determinants of Health
classification from clinical notes using Large Language Models.

Companion code for:
  Huang, Vurgun et al. "Extraction of Social Determinants of Health From
  Patient-Reported and Clinician-Documented Measures Using Large Language
  Models: Algorithm Development and Validation". doi:10.2196/99147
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

__version__ = "2.1.0"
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

