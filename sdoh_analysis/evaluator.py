"""
Evaluation module for SDOH analysis.

Provides:
  - Standard classification metrics (accuracy, kappa, F1, precision, recall)
  - Error extraction and categorisation helpers
  - Inter-annotator agreement (IAA) computation
  - Documented-vs-reported SDOH comparison
  - McNemar's test for paired model comparisons
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import (
    NOTE_LEVEL_ERROR_TYPES,
    PATIENT_LEVEL_ERROR_TYPES,
    PERFORMANCE_THRESHOLDS,
    SDOHConfig,
)


# -----------------------------------------------------------------------
# Core metrics
# -----------------------------------------------------------------------

class SDOHEvaluator:
    """Compute evaluation metrics for SDOH classification predictions."""

    def __init__(self, config: SDOHConfig):
        self.config = config

    # ----- per-domain metrics -------------------------------------------

    def calculate_metrics(
        self, y_true: List, y_pred: List, labels: Optional[List] = None
    ) -> Dict[str, Any]:
        """Return accuracy, kappa, per-class and averaged P/R/F1."""
        if labels is None:
            labels = sorted(set(y_true) | set(y_pred))

        metrics: Dict[str, Any] = {
            "accuracy": accuracy_score(y_true, y_pred),
            "kappa": cohen_kappa_score(y_true, y_pred),
        }

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, zero_division=0
        )

        metrics["per_class"] = {
            lbl: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
            for lbl, p, r, f, s in zip(labels, precision, recall, f1, support)
        }

        metrics["macro"] = {
            "precision": float(np.mean(precision)),
            "recall": float(np.mean(recall)),
            "f1": float(np.mean(f1)),
        }

        weights = support / np.sum(support) if np.sum(support) > 0 else np.ones_like(support)
        metrics["weighted"] = {
            "precision": float(np.sum(precision * weights)),
            "recall": float(np.sum(recall * weights)),
            "f1": float(np.sum(f1 * weights)),
        }

        return metrics

    # ----- evaluate predictions against gold standard --------------------

    def evaluate(
        self,
        pred_df: pd.DataFrame,
        gold_df: pd.DataFrame,
        merge_key: str = "record_id",
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate predictions for every SDOH domain.

        Parameters
        ----------
        pred_df : DataFrame with columns for each SDOH domain prediction.
        gold_df : DataFrame with gold-standard labels.
        merge_key : column to join on (``record_id`` or ``csn``).
        """
        results: Dict[str, Dict[str, Any]] = {}

        for domain, display in self.config.category_mapping.items():
            pred_col = domain
            gold_col = display  # column name in gold file

            if pred_col not in pred_df.columns or gold_col not in gold_df.columns:
                continue

            merged = pd.merge(
                pred_df[[merge_key, pred_col]].rename(columns={pred_col: "pred"}),
                gold_df[[merge_key, gold_col]].rename(columns={gold_col: "gold"}),
                on=merge_key,
                how="inner",
            )

            if merged.empty:
                continue

            merged = self._normalise_binary(merged, domain)
            labels = sorted(set(merged["pred"]) | set(merged["gold"]))
            results[domain] = self.calculate_metrics(
                merged["gold"].tolist(), merged["pred"].tolist(), labels
            )

        return results

    # ----- threshold checks ----------------------------------------------

    @staticmethod
    def check_thresholds(accuracy: float, kappa: float) -> str:
        """Return 'clinical', 'research', or 'below'."""
        cd = PERFORMANCE_THRESHOLDS["clinical_deployment"]
        ra = PERFORMANCE_THRESHOLDS["research_acceptable"]
        if accuracy >= cd["accuracy"] and kappa >= cd["kappa"]:
            return "clinical"
        if accuracy >= ra["accuracy"] and kappa >= ra["kappa"]:
            return "research"
        return "below"

    # ----- McNemar's test ------------------------------------------------

    @staticmethod
    def mcnemar_test(
        y_true: List, y_pred_a: List, y_pred_b: List
    ) -> Dict[str, float]:
        """McNemar's test comparing two models on paired predictions."""
        correct_a = [p == t for p, t in zip(y_pred_a, y_true)]
        correct_b = [p == t for p, t in zip(y_pred_b, y_true)]

        # b01 = A correct, B wrong; b10 = A wrong, B correct
        b01 = sum(a and not b for a, b in zip(correct_a, correct_b))
        b10 = sum(not a and b for a, b in zip(correct_a, correct_b))

        n = b01 + b10
        if n == 0:
            return {"statistic": 0.0, "p_value": 1.0}

        # Exact binomial test (two-sided)
        p_value = stats.binom_test(b01, n, 0.5)
        return {"statistic": float((b01 - b10) ** 2 / n), "p_value": float(p_value)}

    # ----- inter-annotator agreement -------------------------------------

    @staticmethod
    def compute_iaa(
        annotator1: List, annotator2: List, level: str = "note"
    ) -> Dict[str, float]:
        """Compute IAA metrics.

        For note-level: absolute match rate and Cohen's kappa.
        For sentence-level: absolute match rate and positive specific agreement.
        """
        a1, a2 = np.array(annotator1), np.array(annotator2)
        match_rate = float(np.mean(a1 == a2))

        result: Dict[str, float] = {"absolute_match_rate": match_rate}

        if level == "note":
            result["kappa"] = float(cohen_kappa_score(a1, a2))
        else:
            # Positive specific agreement (= average F-measure between annotators)
            tp = int(np.sum((a1 == "Presence") & (a2 == "Presence")))
            fp = int(np.sum((a1 == "Absence") & (a2 == "Presence")))
            fn = int(np.sum((a1 == "Presence") & (a2 == "Absence")))
            denom = 2 * tp + fp + fn
            result["positive_specific_agreement"] = (2 * tp / denom) if denom > 0 else 0.0

        return result

    # ----- documented vs reported SDOH -----------------------------------

    @staticmethod
    def compare_documented_vs_reported(
        df: pd.DataFrame,
        domain: str,
        doc_col: str,
        rep_col: str,
    ) -> Dict[str, Any]:
        """Compare clinician-documented labels with patient-reported labels.

        Returns agreement rate, kappa, and directional discrepancy counts.
        """
        valid = df[[doc_col, rep_col]].dropna()
        if valid.empty:
            return {}

        doc = valid[doc_col].tolist()
        rep = valid[rep_col].tolist()

        agreement = float(np.mean([d == r for d, r in zip(doc, rep)]))
        kappa = float(cohen_kappa_score(doc, rep))

        disc = valid[valid[doc_col] != valid[rep_col]]
        return {
            "domain": domain,
            "agreement": agreement,
            "kappa": kappa,
            "n": len(valid),
            "n_discrepancies": len(disc),
        }

    # ----- error extraction helpers --------------------------------------

    @staticmethod
    def extract_errors(
        pred_df: pd.DataFrame,
        gold_df: pd.DataFrame,
        domain: str,
        pred_col: str,
        gold_col: str,
        merge_key: str = "record_id",
    ) -> pd.DataFrame:
        """Return rows where prediction ≠ gold standard."""
        merged = pd.merge(
            pred_df, gold_df, on=merge_key, how="inner", suffixes=("_pred", "_gold")
        )
        errors = merged[merged[pred_col] != merged[gold_col]].copy()
        errors["domain"] = domain
        return errors

    # ----- internal helpers -----------------------------------------------

    def _normalise_binary(self, df: pd.DataFrame, domain: str) -> pd.DataFrame:
        """Harmonise Presence/Absence labels for binary domains."""
        binary_domains = {
            "Financial_Toxicity",
            "Moderate_Severe_Distress",
            "Food_Insecurity",
        }
        if domain not in binary_domains:
            return df

        presence = {"Presence", "Present", "Yes"}
        df = df.copy()
        for col in ("pred", "gold"):
            df[col] = df[col].apply(lambda x: "Presence" if str(x) in presence else "Absence")
        return df
