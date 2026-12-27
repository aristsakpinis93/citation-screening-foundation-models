"""Evaluation metrics for citation screening.

Implements WSS@95%, AWSS@95%, and nWSS@95% exactly as defined in the encoder paper.
"""

import numpy as np


def compute_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
) -> dict:
    """Compute confusion matrix components."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def compute_recall(cm: dict) -> float:
    """Compute recall (sensitivity) from confusion matrix."""
    tp, fn = cm["tp"], cm["fn"]
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def compute_wss_at_r(cm: dict, r: float = 0.95) -> float | None:
    """Compute Work Saved over Sampling at recall r.

    WSS@r = (TN + FN) / N - (1 - r)

    Returns None if the model does not achieve the target recall.
    """
    actual_recall = compute_recall(cm)
    if actual_recall < r:
        return None

    n = cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"]
    if n == 0:
        return None

    wss = (cm["tn"] + cm["fn"]) / n - (1 - r)
    return round(wss, 6)


def compute_awss_at_r(cm: dict, r: float = 0.95) -> float | None:
    """Compute Adapted Work Saved over Sampling at recall r.

    AWSS@r = WSS@r / (1 - p)

    where p = proportion of included (positive) examples = P / (N + P)
    Equivalently: AWSS@r = WSS@r * (N_total) / (N_total - P)
                         = WSS@r * (N + P) / N

    where N = number of excluded, P = number of included.
    """
    wss = compute_wss_at_r(cm, r)
    if wss is None:
        return None

    n_total = cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"]
    n_positive = cm["tp"] + cm["fn"]

    # p = proportion of included examples
    p = n_positive / n_total if n_total > 0 else 0

    if p >= 1.0:
        return None

    awss = wss / (1 - p)
    return round(awss, 6)


def compute_nwss_at_r(cm: dict, r: float = 0.95) -> float | None:
    """Compute normalized Work Saved over Sampling at recall r.

    nWSS@r = TN / (TN + FP) = TNR (True Negative Rate / Specificity)

    Returns None if the model does not achieve the target recall.
    """
    actual_recall = compute_recall(cm)
    if actual_recall < r:
        return None

    if cm["tn"] + cm["fp"] == 0:
        return None

    nwss = cm["tn"] / (cm["tn"] + cm["fp"])
    return round(nwss, 6)


def compute_threshold_metrics(
    y_true: list[int],
    scores: list[float],
    r: float = 0.95,
) -> dict | None:
    """Compute WSS/AWSS/nWSS by thresholding continuous scores at target recall.

    This is the proper way to compare with the encoder paper:
    1. Rank papers by score descending (highest = most likely INCLUDE)
    2. Find the threshold where we achieve exactly ≥ r recall
    3. Papers above threshold → INCLUDE, below → EXCLUDE
    4. Compute metrics at that threshold

    Returns None if scores are unavailable or all None.
    """
    y_true = np.array(y_true)
    scores = np.array(scores, dtype=float)

    # Check we have valid scores
    if len(scores) == 0 or np.all(np.isnan(scores)):
        return None

    n_positive = int(np.sum(y_true == 1))
    if n_positive == 0:
        return None

    target_tp = int(np.ceil(r * n_positive))  # Number of TPs needed for ≥r recall

    # Sort by score descending — highest confidence first
    sorted_indices = np.argsort(-scores)
    sorted_true = y_true[sorted_indices]

    # Walk down the ranking, counting TPs until we hit the target
    tp_count = 0
    threshold_idx = len(sorted_true)  # Default: include everything
    for i, label in enumerate(sorted_true):
        if label == 1:
            tp_count += 1
        if tp_count >= target_tp:
            threshold_idx = i + 1  # Include papers up to this index
            break

    # Papers at indices 0..threshold_idx-1 are INCLUDED, rest EXCLUDED
    y_pred = np.zeros(len(y_true), dtype=int)
    y_pred[sorted_indices[:threshold_idx]] = 1

    cm = compute_confusion_matrix(y_true.tolist(), y_pred.tolist())
    actual_recall = compute_recall(cm)

    n_total = len(y_true)
    p = n_positive / n_total

    wss = (cm["tn"] + cm["fn"]) / n_total - (1 - r)
    awss = wss / (1 - p) if p < 1.0 else None
    nwss = cm["tn"] / (cm["tn"] + cm["fp"]) if (cm["tn"] + cm["fp"]) > 0 else None

    return {
        "wss_at_95": round(wss, 6),
        "awss_at_95": round(awss, 6) if awss is not None else None,
        "nwss_at_95": round(nwss, 6) if nwss is not None else None,
        "recall_at_threshold": round(actual_recall, 6),
        "threshold_idx": int(threshold_idx),
        "n_included_at_threshold": int(threshold_idx),
        "n_total": n_total,
        "n_positive": n_positive,
        "confusion_matrix": cm,
    }


def compute_all_metrics(
    y_true: list[int],
    y_pred: list[int],
    scores: list[float | None] | None = None,
    r: float = 0.95,
) -> dict:
    """Compute all metrics for a single fold evaluation.

    Returns a dict with:
    - binary_metrics: from raw INCLUDE/EXCLUDE decisions (recall may != 95%)
    - threshold_metrics: from continuous scores thresholded at 95% recall (comparable to encoder paper)
    """
    cm = compute_confusion_matrix(y_true, y_pred)
    recall = compute_recall(cm)

    result = {
        "binary_metrics": {
            "confusion_matrix": cm,
            "recall": round(recall, 6),
            "wss_at_95": compute_wss_at_r(cm, r),
            "awss_at_95": compute_awss_at_r(cm, r),
            "nwss_at_95": compute_nwss_at_r(cm, r),
        },
        "threshold_metrics": None,
        "n_total": len(y_true),
        "n_positive": sum(y_true),
        "n_negative": len(y_true) - sum(y_true),
    }

    # Compute threshold-based metrics if we have continuous scores
    if scores is not None:
        valid_scores = [s if s is not None else 0.5 for s in scores]  # default 0.5 for missing
        n_valid = sum(1 for s in scores if s is not None)
        if n_valid > 0:
            result["threshold_metrics"] = compute_threshold_metrics(y_true, valid_scores, r)
            result["n_scores_available"] = n_valid
            result["n_scores_missing"] = len(scores) - n_valid

    return result


def aggregate_fold_metrics(fold_metrics: list[dict]) -> dict:
    """Aggregate metrics across folds (10x2 = 20 folds).

    Aggregates both binary metrics and threshold-based metrics.
    Binary: average only over folds where recall >= 95%.
    Threshold: average over all folds (threshold always achieves ~95% recall).
    """

    def _safe_mean(values):
        valid = [v for v in values if v is not None]
        if not valid:
            return None
        return round(float(np.mean(valid)), 3)

    # Binary metrics (from raw INCLUDE/EXCLUDE decisions)
    binary = [m.get("binary_metrics", m) for m in fold_metrics]
    binary_wss = [b.get("wss_at_95") for b in binary]
    binary_awss = [b.get("awss_at_95") for b in binary]
    binary_nwss = [b.get("nwss_at_95") for b in binary]
    binary_recall = [b.get("recall") for b in binary]

    # Threshold metrics (from continuous scores, comparable to encoder paper)
    threshold = [m.get("threshold_metrics") for m in fold_metrics]
    threshold_wss = [t["wss_at_95"] for t in threshold if t is not None]
    threshold_awss = [t["awss_at_95"] for t in threshold if t is not None]
    threshold_nwss = [t["nwss_at_95"] for t in threshold if t is not None]
    threshold_recall = [t["recall_at_threshold"] for t in threshold if t is not None]

    return {
        # Threshold-based (primary — comparable to encoder paper)
        "threshold": {
            "avg_wss_at_95": _safe_mean(threshold_wss),
            "avg_awss_at_95": _safe_mean(threshold_awss),
            "avg_nwss_at_95": _safe_mean(threshold_nwss),
            "avg_recall": _safe_mean(threshold_recall),
            "n_folds_with_scores": len(threshold_wss),
        },
        # Binary decision (secondary — raw LLM performance)
        "binary": {
            "avg_wss_at_95": _safe_mean(binary_wss),
            "avg_awss_at_95": _safe_mean(binary_awss),
            "avg_nwss_at_95": _safe_mean(binary_nwss),
            "avg_recall": _safe_mean(binary_recall),
            "n_folds_above_95_recall": sum(1 for w in binary_wss if w is not None),
        },
        "n_folds": len(fold_metrics),
        "fold_metrics": fold_metrics,
    }
