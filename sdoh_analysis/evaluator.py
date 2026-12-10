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
        if not len(y_true) or len(y_true) != len(y_pred):
            raise ValueError("Labels must have equal, nonzero lengths")
        if labels is None:
            labels = sorted(set(y_true) | set(y_pred))

        metrics: Dict[str, Any] = {
            "accuracy": accuracy_score(y_true, y_pred),
            "kappa": (float("nan") if len(set(y_true) | set(y_pred)) == 1
                      else cohen_kappa_score(y_true, y_pred)),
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

    @staticmethod
    def _check_keys(df, key, name):
        if key not in df or df[key].isna().any() or df[key].duplicated().any():
            raise ValueError(f"{name}: {key} must exist, be nonmissing and unique")

    def evaluate(self, pred_df, gold_df, merge_key="record_id"):
        """Strict evaluation of supplied domains; no dropped or invalid records.

        Omitted domains may be evaluated separately. Every supplied domain must
        have a matching reference column and identical ID coverage.
        """
        self._check_keys(pred_df, merge_key, "predictions")
        self._check_keys(gold_df, merge_key, "reference")
        pred_ids, gold_ids = set(pred_df[merge_key]), set(gold_df[merge_key])
        if pred_ids != gold_ids:
            raise ValueError(f"Unmatched IDs: {len(pred_ids-gold_ids)} prediction-only, "
                             f"{len(gold_ids-pred_ids)} reference-only")
        domains = [d for d in self.config.category_mapping if d in pred_df]
        if not domains:
            raise ValueError("No prediction domain columns. Parse raw CLI output first.")
        results = {}
        for domain in domains:
            display = self.config.category_mapping[domain]
            if display not in gold_df:
                raise ValueError(f"Missing reference column: {display}")
            status = f"{domain}_status"
            if status in pred_df and not pred_df[status].eq("ok").all():
                raise ValueError(f"{domain}: non-ok inference status; resolve failures before evaluation")
            merged = pd.merge(
                pred_df[[merge_key, domain]].rename(columns={domain: "pred"}),
                gold_df[[merge_key, display]].rename(columns={display: "gold"}),
                on=merge_key, validate="one_to_one")
            if merged.empty:
                raise ValueError("No records to evaluate")
            merged = self._normalise_binary(merged, domain)
            valid = self.config.valid_labels[domain]
            for col in ("pred", "gold"):
                invalid = ~merged[col].isin(valid)
                if invalid.any():
                    raise ValueError(f"{domain}: {int(invalid.sum())} invalid/missing {col} labels")
            results[domain] = self.calculate_metrics(
                merged.gold.tolist(), merged.pred.tolist())
            results[domain]["n"] = len(merged)
        return results

    def evaluate_batches(self, pred_df, gold_df, merge_key="record_id",
                         batch_col="batch", batches=(2, 3, 4, 5), ddof=0):
        """Equal-weight batch aggregation; undefined kappas omitted, not zeroed.

        Reference data must supply batch IDs; predictions may also supply them.
        Defaults to population SD (ddof=0); original SD convention needs run-record
        confirmation. All five domains and all requested batches are required.
        """
        if ddof not in (0, 1):
            raise ValueError("ddof must be 0 or 1")
        if len(set(batches)) != len(batches) or len(batches) <= ddof:
            raise ValueError("Provide distinct batches and enough batches for SD")
        self._check_keys(pred_df, merge_key, "predictions")
        self._check_keys(gold_df, merge_key, "reference")
        if batch_col not in gold_df or gold_df[batch_col].isna().any():
            raise ValueError("Reference data must contain nonmissing batch IDs")
        if set(pred_df[merge_key]) != set(gold_df[merge_key]):
            raise ValueError("Prediction/reference ID coverage differs")
        if batch_col in pred_df:
            aligned = pred_df[[merge_key,batch_col]].merge(
                gold_df[[merge_key,batch_col]], on=merge_key, validate="one_to_one")
            if not aligned[f"{batch_col}_x"].eq(aligned[f"{batch_col}_y"]).all():
                raise ValueError("Prediction/reference batch assignments differ")
        domains = list(self.config.category_mapping)
        if any(d not in pred_df for d in domains):
            raise ValueError("Study summary requires all five prediction domains")
        per_batch = {}
        for batch in batches:
            gold = gold_df[gold_df[batch_col].eq(batch)]
            if gold.empty:
                raise ValueError(f"Missing validation batch {batch}")
            pred = pred_df[pred_df[merge_key].isin(gold[merge_key])]
            per_batch[batch] = self.evaluate(pred, gold, merge_key)
        def summary(values):
            finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
            return {"mean": float(finite.mean()) if len(finite) else float("nan"),
                    "sd": float(finite.std(ddof=ddof)) if len(finite)>ddof else float("nan"),
                    "n_defined": len(finite)}
        by_domain = {d: {metric: summary([per_batch[b][d][metric] for b in batches])
                         for metric in ("accuracy", "kappa")} for d in domains}
        batch_accuracy = [np.mean([per_batch[b][d]["accuracy"] for d in domains])
                          for b in batches]
        return {"batches": per_batch, "domains": by_domain,
                "overall": {"accuracy": summary(batch_accuracy),
                            "kappa": summary([by_domain[d]["kappa"]["mean"] for d in domains])},
                "sd_ddof": ddof,
                "undefined_kappa": "Omitted from means; zero kappas retained"}

    # ----- threshold checks ----------------------------------------------

    @staticmethod
    def check_thresholds(accuracy: float, kappa: float) -> str:
        """Return a study-benchmark status, not clinical readiness."""
        if not np.isfinite(accuracy) or not np.isfinite(kappa):
            return "undefined"
        threshold = PERFORMANCE_THRESHOLDS["study_benchmark"]
        return ("meets_study_benchmark" if accuracy >= threshold["accuracy"]
                and kappa >= threshold["kappa"] else "below_study_benchmark")

    # ----- McNemar's test ------------------------------------------------

    @staticmethod
    def mcnemar_test(
        y_true: List, y_pred_a: List, y_pred_b: List
    ) -> Dict[str, float]:
        """McNemar's test comparing two models on paired predictions."""
        if not len(y_true) or not (len(y_true) == len(y_pred_a) == len(y_pred_b)):
            raise ValueError("Paired inputs must have equal, nonzero lengths")
        correct_a = [p == t for p, t in zip(y_pred_a, y_true)]
        correct_b = [p == t for p, t in zip(y_pred_b, y_true)]

        # b01 = A correct, B wrong; b10 = A wrong, B correct
        b01 = sum(a and not b for a, b in zip(correct_a, correct_b))
        b10 = sum(not a and b for a, b in zip(correct_a, correct_b))

        n = b01 + b10
        if n == 0:
            return {"statistic": 0.0, "p_value": 1.0}

        # Exact binomial test (two-sided)
        p_value = stats.binomtest(b01, n, p=0.5, alternative="two-sided").pvalue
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
        SDOHEvaluator._check_keys(pred_df, merge_key, "predictions")
        SDOHEvaluator._check_keys(gold_df, merge_key, "reference")
        if set(pred_df[merge_key]) != set(gold_df[merge_key]):
            raise ValueError("Prediction/reference ID coverage differs")
        merged = pd.merge(
            pred_df[[merge_key, pred_col]].rename(columns={pred_col: "prediction"}),
            gold_df[[merge_key, gold_col]].rename(columns={gold_col: "reference"}),
            on=merge_key, validate="one_to_one")
        if merged[["prediction", "reference"]].isna().any().any():
            raise ValueError("Missing labels must be resolved before error extraction")
        errors = merged[merged.prediction != merged.reference].copy()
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

        aliases = {"Presence": "Presence", "Present": "Presence", "Yes": "Presence",
                   "Absence": "Absence", "Absent": "Absence", "No": "Absence"}
        df = df.copy()
        for col in ("pred", "gold"):
            df[col] = df[col].map(aliases)
        return df

