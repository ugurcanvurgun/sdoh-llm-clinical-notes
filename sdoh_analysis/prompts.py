"""
Prompt management for SDOH classification.

Loads prompts from the canonical JSON file (prompts/sdoh_prompts.json) so that
the same prompt text is shared between the Python package and any standalone
inference scripts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional


_PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompts" / "sdoh_prompts.json"


def load_prompts(path: Optional[Path] = None) -> Dict[str, str]:
    """Load all SDOH prompts from the JSON file.

    Parameters
    ----------
    path : Path, optional
        Override the default prompt file location.

    Returns
    -------
    dict
        Mapping from domain key to prompt template string.
    """
    prompt_path = path or _PROMPT_FILE
    with prompt_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def get_prompt(domain: str, prompts: Optional[Dict[str, str]] = None) -> str:
    """Return the prompt template for a single SDOH domain.

    Parameters
    ----------
    domain : str
        One of: Employment, Financial_Toxicity, Moderate_Severe_Distress,
        Food_Insecurity, Physical_Activity.
    prompts : dict, optional
        Pre-loaded prompt dict.  If *None* the JSON file is read on each call.

    Returns
    -------
    str
        The prompt template with a ``{text}`` placeholder for the note text.
    """
    if prompts is None:
        prompts = load_prompts()
    if domain not in prompts:
        raise KeyError(
            f"Unknown domain '{domain}'. Available: {sorted(prompts)}"
        )
    return prompts[domain]


def fill_prompt(domain: str, note_text: str,
                prompts: Optional[Dict[str, str]] = None) -> str:
    """Return a ready-to-send prompt with the note text substituted in."""
    template = get_prompt(domain, prompts)
    return template.format(text=note_text)

