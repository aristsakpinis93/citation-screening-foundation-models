#!/usr/bin/env python3
"""Derive the deployment threshold-calibration table from the result files.

Per zero-shot model: the mean recall obtained when a 95%-recall threshold fitted on the
training fold is transferred to the held-out test fold, and the mean work-saved
loss relative to the oracle (test-fold-fitted) threshold.

Definitions:

  Work saved at achieved recall r_a, for a threshold applied to a fold of size N:
      WS(t) = (TN(t) + FN(t)) / N - (1 - r_a)
  i.e. the fraction of records the reviewer does not have to screen, minus the
  fraction a random sample achieving the same recall would have skipped. This is
  the WSS@r estimator of metrics.compute_wss_at_r evaluated at the recall the
  threshold actually attains, NOT at the nominal 95%: the 5% (1 - r) correction
  is retained but computed at r_a, so a threshold that saves work by missing
  positives is not credited for the recall it failed to reach.

  Work-saved loss = WS(oracle threshold) - WS(transferred threshold),
  in percentage points, averaged over the 20 folds, then over the 20 datasets.
  Positive = the transferred threshold saves less work than the oracle.

The oracle threshold is fitted on the test fold itself (the retrospective
operating point the WSS@95% values elsewhere in the paper assume); the
transferred threshold is fitted on the train fold and applied unchanged.

Fold construction reuses experiment._create_fold_indices, and thresholding
reuses the same rank-and-walk rule as metrics.compute_threshold_metrics, so this
script cannot drift from the main pipeline's definitions.

Writes analysis/tables/calibration.csv.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from citation_screening.experiment import _create_fold_indices  # noqa: E402

RESULTS = ROOT / "results"
# Label-token models: results directory of the label-token scorer.
SCORED = ROOT / "results_logprob"
SCORED_MODELS = {"glm_5", "kimi_k25", "mistral_large_3"}
OUT = ROOT / "analysis" / "tables" / "calibration.csv"

MODELS = [
    ("claude_sonnet_46", "Claude Sonnet 4.6"),
    ("glm_5", "GLM-5"),
    ("kimi_k25", "Kimi K2.5"),
    ("mistral_large_3", "Mistral Large 3"),
]

R = 0.95


def _threshold_score(y_true: np.ndarray, scores: np.ndarray, r: float = R):
    """Lowest score still included when walking the ranking to >= r recall.

    Mirrors metrics.compute_threshold_metrics: rank by score descending, walk
    until ceil(r * n_pos) true positives are covered. Returns the score at that
    cut, which is what gets transferred across folds.
    """
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return None
    target_tp = int(np.ceil(r * n_pos))
    order = np.argsort(-scores)
    tp = 0
    for idx in order:
        if y_true[idx] == 1:
            tp += 1
        if tp >= target_tp:
            return float(scores[idx])
    return float(scores[order[-1]])


def _work_saved(y_true: np.ndarray, scores: np.ndarray, thresh: float):
    """Work saved by including every record with score >= thresh.

    Returns (work_saved, achieved_recall). The (1 - r) correction uses the
    recall actually achieved, so missing positives is never rewarded.
    """
    y_pred = (scores >= thresh).astype(int)
    n = len(y_true)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    n_pos = tp + fn
    recall = tp / n_pos if n_pos else 0.0
    ws = (tn + fn) / n - (1.0 - recall)
    return ws, recall


def main() -> None:
    rows = []
    for model_key, label in MODELS:
        src = SCORED if model_key in SCORED_MODELS else RESULTS
        files = sorted(src.glob(f"*__{model_key}__zero_shot__abstract.json"))
        if not files:
            print(f"WARN no files for {model_key}", file=sys.stderr)
            continue

        ds_recall, ds_loss, ds_oracle, ds_trans = [], [], [], []
        n_below = 0
        n_cells = 0

        for fp in files:
            data = json.loads(fp.read_text())
            responses = data["full_pass"]["raw_responses"]
            y_all = np.array([r["true_label"] for r in responses])
            s_all = np.array(
                [
                    r["relevance_score"] if r.get("relevance_score") is not None else 0.5
                    for r in responses
                ],
                dtype=float,
            )

            f_recall, f_loss, f_oracle, f_trans = [], [], [], []
            for *_, train_idx, test_idx in _create_fold_indices(y_all.tolist()):
                y_tr, s_tr = y_all[train_idx], s_all[train_idx]
                y_te, s_te = y_all[test_idx], s_all[test_idx]

                t_train = _threshold_score(y_tr, s_tr)
                t_oracle = _threshold_score(y_te, s_te)
                if t_train is None or t_oracle is None:
                    continue

                ws_tr, rec_tr = _work_saved(y_te, s_te, t_train)
                ws_or, _ = _work_saved(y_te, s_te, t_oracle)

                f_recall.append(rec_tr)
                f_loss.append((ws_or - ws_tr) * 100.0)
                f_oracle.append(ws_or)
                f_trans.append(ws_tr)

            if not f_recall:
                continue
            ds_recall.append(float(np.mean(f_recall)))
            ds_loss.append(float(np.mean(f_loss)))
            ds_oracle.append(float(np.mean(f_oracle)))
            ds_trans.append(float(np.mean(f_trans)))
            n_cells += 1
            if np.mean(f_recall) < R:
                n_below += 1

        rows.append(
            {
                "Model (ZS)": label,
                "Train-calibrated recall": round(float(np.mean(ds_recall)) * 100, 1),
                "Recall min (dataset mean)": round(float(np.min(ds_recall)) * 100, 1),
                "Recall max (dataset mean)": round(float(np.max(ds_recall)) * 100, 1),
                "Work-saved loss vs oracle (pp)": round(float(np.mean(ds_loss)), 1),
                "Work saved transferred": round(float(np.mean(ds_trans)) * 100, 1),
                "Work saved oracle": round(float(np.mean(ds_oracle)) * 100, 1),
                "Datasets below 95% recall": f"{n_below}/{n_cells}",
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {OUT.relative_to(ROOT)}\n")
    for r in rows:
        print(
            f"  {r['Model (ZS)']:20s} recall {r['Train-calibrated recall']:5.1f}%  "
            f"loss {r['Work-saved loss vs oracle (pp)']:4.1f}pp  "
            f"(ws {r['Work saved transferred']:.1f} vs oracle {r['Work saved oracle']:.1f})  "
            f"below-target {r['Datasets below 95% recall']}"
        )


if __name__ == "__main__":
    main()
