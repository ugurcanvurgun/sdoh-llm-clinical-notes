"""
Visualization module for SDOH analysis.

Generates publication-quality figures (300 DPI, PDF + PNG) matching the
manuscript figure set:
  - Model comparison (bar chart + heatmap)
  - Validation consistency across batches
  - Note-level vs patient-level performance
  - Error type distribution (pie / donut)
  - Documented vs reported SDOH agreement
  - Inter-annotator agreement (sentence + note level)
  - Label distribution
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import PERFORMANCE_THRESHOLDS, SDOHConfig

# High-quality defaults
plt.style.use("default")
sns.set_palette("husl")
_RC = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
}
plt.rcParams.update(_RC)


class SDOHVisualizer:
    """Create publication-ready figures for the SDOH study."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _save(self, fig, name: str) -> str:
        for ext in ("png", "pdf"):
            fig.savefig(
                os.path.join(self.output_dir, f"{name}.{ext}"),
                bbox_inches="tight",
            )
        plt.close(fig)
        return os.path.join(self.output_dir, f"{name}.png")

    @staticmethod
    def _short(model: str) -> str:
        _MAP = {
            "openai-gpt-4-1": "GPT-4.1",
            "openai-gpt-4o-mini-chat": "GPT-4o-mini",
            "openai-o3-mini-chat": "GPT-o3",
            "openai-gpt-5": "GPT-5",
            "openai-gpt-5-mini": "GPT-5-mini",
        }
        return _MAP.get(model, model.replace("openai-", "").replace("-chat", ""))

    # ------------------------------------------------------------------
    # Model comparison bar chart (Figure 3A style)
    # ------------------------------------------------------------------

    def model_comparison_bar(
        self,
        model_accuracies: Dict[str, Dict[str, float]],
        filename: str = "model_comparison_overall",
    ) -> str:
        """Bar chart: average note-level and patient-level accuracy per model.

        Parameters
        ----------
        model_accuracies : {model_name: {"note": float, "patient": float}}
        """
        models = list(model_accuracies.keys())
        note_acc = [model_accuracies[m]["note"] for m in models]
        pat_acc = [model_accuracies[m]["patient"] for m in models]

        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(models))
        w = 0.35
        ax.bar(x - w / 2, note_acc, w, label="Note-Level", alpha=0.85)
        ax.bar(x + w / 2, pat_acc, w, label="Patient-Level", alpha=0.85)

        cd = PERFORMANCE_THRESHOLDS["clinical_deployment"]["accuracy"]
        ra = PERFORMANCE_THRESHOLDS["research_acceptable"]["accuracy"]
        ax.axhline(cd, color="red", ls="-", lw=1, label=f"Clinical ({cd})")
        ax.axhline(ra, color="orange", ls="--", lw=1, label=f"Research ({ra})")

        ax.set_xticks(x)
        ax.set_xticklabels([self._short(m) for m in models], rotation=30, ha="right")
        ax.set_ylabel("Accuracy")
        ax.set_title("Model Performance — Development Set (Batch 1)")
        ax.legend(loc="lower right")
        ax.set_ylim(0.7, 1.02)
        ax.grid(axis="y", alpha=0.3)

        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # Accuracy heatmap (Figure 3B style)
    # ------------------------------------------------------------------

    def accuracy_heatmap(
        self,
        data: pd.DataFrame,
        filename: str = "model_comparison_heatmap",
    ) -> str:
        """Heatmap: model × domain accuracy.

        Parameters
        ----------
        data : DataFrame with columns Model, Domain, Accuracy.
        """
        pivot = data.pivot(index="Model", columns="Domain", values="Accuracy")
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            vmin=0.75,
            vmax=1.0,
            cbar_kws={"label": "Accuracy"},
            ax=ax,
        )
        ax.set_title("Note-Level Accuracy by Model and SDOH Domain")
        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # Validation consistency (Figure 4A style)
    # ------------------------------------------------------------------

    def validation_consistency(
        self,
        batch_domain_acc: Dict[int, Dict[str, float]],
        filename: str = "validation_consistency",
    ) -> str:
        """Grouped bar chart: note-level accuracy per domain per batch.

        Parameters
        ----------
        batch_domain_acc : {batch_num: {domain_display: accuracy}}
        """
        batches = sorted(batch_domain_acc.keys())
        domains = list(next(iter(batch_domain_acc.values())).keys())

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(domains))
        w = 0.8 / len(batches)

        for i, b in enumerate(batches):
            vals = [batch_domain_acc[b].get(d, 0) for d in domains]
            ax.bar(x + i * w, vals, w, label=f"Batch {b}", alpha=0.85)

        cd = PERFORMANCE_THRESHOLDS["clinical_deployment"]["accuracy"]
        ra = PERFORMANCE_THRESHOLDS["research_acceptable"]["accuracy"]
        ax.axhline(cd, color="red", ls="-", lw=1)
        ax.axhline(ra, color="orange", ls="--", lw=1)

        ax.set_xticks(x + w * (len(batches) - 1) / 2)
        ax.set_xticklabels(domains, rotation=30, ha="right")
        ax.set_ylabel("Accuracy")
        ax.set_title("GPT-4.1 Validation — Note-Level Accuracy Across Batches")
        ax.legend()
        ax.set_ylim(0.7, 1.02)
        ax.grid(axis="y", alpha=0.3)

        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # Note vs Patient bar chart (Figure 4B style)
    # ------------------------------------------------------------------

    def note_vs_patient(
        self,
        domain_note: Dict[str, float],
        domain_patient: Dict[str, float],
        filename: str = "note_vs_patient",
    ) -> str:
        """Side-by-side bars comparing note-level and patient-level accuracy."""
        domains = list(domain_note.keys())
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(domains))
        w = 0.35
        ax.bar(x - w / 2, [domain_note[d] for d in domains], w, label="Note-Level")
        ax.bar(x + w / 2, [domain_patient[d] for d in domains], w, label="Patient-Level")
        ax.set_xticks(x)
        ax.set_xticklabels(domains, rotation=30, ha="right")
        ax.set_ylabel("Accuracy")
        ax.set_title("GPT-4.1 — Note-Level vs Patient-Level Accuracy")
        ax.legend()
        ax.set_ylim(0.5, 1.05)
        ax.grid(axis="y", alpha=0.3)
        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # Error type pie / donut (Figure 5 style)
    # ------------------------------------------------------------------

    def error_pie(
        self,
        error_counts: Dict[str, int],
        title: str = "Error Type Distribution",
        filename: str = "error_distribution",
    ) -> str:
        """Donut chart for error type distribution."""
        labels = list(error_counts.keys())
        sizes = list(error_counts.values())

        fig, ax = plt.subplots(figsize=(7, 7))
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            pctdistance=0.75,
        )
        centre = plt.Circle((0, 0), 0.45, fc="white")
        ax.add_artist(centre)
        ax.set_title(title)
        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # Documented vs Reported (Figure 6 style)
    # ------------------------------------------------------------------

    def documented_vs_reported(
        self,
        agreement_data: List[Dict[str, Any]],
        filename: str = "documented_vs_reported",
    ) -> str:
        """Dual-panel: agreement % bar chart + kappa with interpretation bands."""
        domains = [d["domain"] for d in agreement_data]
        agreements = [d["agreement"] * 100 for d in agreement_data]
        kappas = [d["kappa"] for d in agreement_data]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Agreement rates
        ax1.barh(domains, agreements, color="steelblue", alpha=0.8)
        ax1.set_xlabel("Agreement (%)")
        ax1.set_title("Agreement Rate")
        ax1.set_xlim(0, 100)
        for i, v in enumerate(agreements):
            ax1.text(v + 1, i, f"{v:.1f}%", va="center")

        # Kappa with bands
        colors_k = ["#d73027", "#fc8d59", "#fee08b", "#d9ef8b", "#91cf60", "#1a9850"]
        bands = [(0, 0.0), (0, 0.20), (0.20, 0.40), (0.40, 0.60), (0.60, 0.80), (0.80, 1.0)]
        band_labels = ["Poor", "Slight", "Fair", "Moderate", "Substantial", "Almost Perfect"]
        for (lo, hi), c, lbl in zip(bands, colors_k, band_labels):
            ax2.axhspan(lo, hi, alpha=0.15, color=c, label=lbl)

        ax2.barh(domains, kappas, color="darkorange", alpha=0.85)
        ax2.set_xlabel("Cohen's κ")
        ax2.set_title("Cohen's Kappa")
        ax2.set_xlim(0, 1.0)
        for i, v in enumerate(kappas):
            ax2.text(v + 0.02, i, f"{v:.2f}", va="center")

        fig.suptitle(
            "Agreement: Clinician-Documented vs Patient-Reported SDOH",
            fontsize=13,
        )
        plt.tight_layout()
        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # IAA figure (Figure 2 style)
    # ------------------------------------------------------------------

    def iaa_bar(
        self,
        iaa_data: Dict[str, Dict[str, float]],
        level: str = "note",
        filename: str = "iaa",
    ) -> str:
        """Grouped bars for inter-annotator agreement by domain.

        Parameters
        ----------
        iaa_data : {domain: {"absolute_match_rate": …, "kappa"|"positive_specific_agreement": …}}
        """
        domains = list(iaa_data.keys())
        amr = [iaa_data[d]["absolute_match_rate"] * 100 for d in domains]
        metric2_key = "kappa" if level == "note" else "positive_specific_agreement"
        metric2_label = "Cohen's κ" if level == "note" else "Positive Specific Agreement"
        metric2 = [iaa_data[d].get(metric2_key, 0) for d in domains]
        if level != "note":
            metric2 = [v * 100 for v in metric2]

        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(domains))
        w = 0.35
        ax.bar(x - w / 2, amr, w, label="Absolute Match Rate (%)")
        ax.bar(x + w / 2, metric2, w, label=metric2_label + (" (%)" if level != "note" else ""))

        ax.axhline(80, color="red", ls="--", lw=1, label="80% threshold")
        ax.set_xticks(x)
        ax.set_xticklabels(domains, rotation=30, ha="right")
        ax.set_ylabel("%" if level != "note" else "Score / %")
        ax.set_title(f"Inter-Annotator Agreement — {level.title()}-Level")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        return self._save(fig, filename)
