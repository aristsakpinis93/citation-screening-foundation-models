#!/usr/bin/env python3
"""Operational 95%-recall thresholds with a finite-sample guarantee.

Companion to derive_calibration.py (the plug-in threshold). Same
folds (experiment._create_fold_indices), same zero-shot scores, same work-saved
definition (derive_calibration._work_saved: correction evaluated at the recall
actually achieved). Only the threshold rule differs.

Threshold rule. On the training fold, sort the m positive scores ascending,
s_(1) <= ... <= s_(m), and include every test record scoring >= s_(k)
(k = 0 means "include everything": no threshold can be justified).

* Conformal (marginal, in expectation): k = floor(alpha * (m + 1)), alpha = 0.05.
  For a test positive exchangeable with the training positives,
  P(score >= s_(k)) >= 1 - k/(m+1) >= 0.95, so expected test recall >= 95%.
  Non-trivial only if m >= 19.
* Tolerance (high probability): largest k such that
  P(coverage of s_(k) >= 0.95) >= 1 - delta, delta = 0.10, where the coverage
  of the k-th smallest of m i.i.d. scores is Beta(m - k + 1, k). Guarantees that
  the *population* recall of the threshold is >= 95% with probability >= 90%.
  Non-trivial only if 0.95^m <= delta, i.e. m >= 45.

Ties (frequent: saturated scores) only add included records, so they can only
raise recall; the guarantees stay valid (conservative). Exchangeability holds
because folds are stratified random splits of the same review.

Scores: results_logprob/ for the three label-token models
(label-token scorer), results/ for Sonnet (self-reported score).

Writes analysis/tables/calibration_conformal.csv (one row per model x rule).
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from citation_screening.experiment import _create_fold_indices  # noqa: E402
from derive_calibration import MODELS, _threshold_score, _work_saved  # noqa: E402

OUT = ROOT / "analysis" / "tables" / "calibration_conformal.csv"
ALPHA, DELTA, R = 0.05, 0.10, 0.95
RESULTS = ROOT / "results"
SCORED = ROOT / "results_logprob"  # label-token models (label-token scorer)
SCORED_MODELS = {"glm_5", "kimi_k25", "mistral_large_3"}


def k_conformal(m: int) -> int:
    return math.floor(ALPHA * (m + 1))


def k_tolerance(m: int) -> int:
    best = 0
    for k in range(1, m + 1):
        # coverage of k-th smallest ~ Beta(m-k+1, k); need P(cov >= R) >= 1-delta
        if beta.sf(R, m - k + 1, k) >= 1 - DELTA:
            best = k
        else:
            break
    return best


def _order_stat_threshold(y_tr, s_tr, k: int) -> float:
    pos = np.sort(s_tr[y_tr == 1])
    if k <= 0 or len(pos) == 0:
        return -np.inf  # include everything
    return float(pos[k - 1])


RULES = {
    "plug-in": None,
    "conformal E[recall]>=95%": k_conformal,
    "tolerance P(recall>=95%)>=90%": k_tolerance,
}


def main() -> None:
    rows = []
    for _ in [None]:
        for model_key, label in MODELS:
            src = SCORED if model_key in SCORED_MODELS else RESULTS
            files = sorted(src.glob(f"*__{model_key}__zero_shot__abstract.json"))
            if len(files) != 20:
                print(f"WARN {model_key}: {len(files)} files", file=sys.stderr)
            acc = {r: {"rec": [], "ws": [], "ws_valid": [], "folds_ok": 0, "folds": 0,
                       "trivial": 0, "ds_ok": 0}
                   for r in RULES}
            for fp in files:
                responses = json.loads(fp.read_text())["full_pass"]["raw_responses"]
                y = np.array([r["true_label"] for r in responses])
                s = np.array([r["relevance_score"] if r.get("relevance_score") is not None
                              else 0.5 for r in responses], dtype=float)
                per = {r: ([], []) for r in RULES}
                for *_, tr, te in _create_fold_indices(y.tolist()):
                    y_tr, s_tr, y_te, s_te = y[tr], s[tr], y[te], s[te]
                    if y_tr.sum() == 0 or y_te.sum() == 0:
                        continue
                    m = int(y_tr.sum())
                    for rule, kfun in RULES.items():
                        valid = True
                        if kfun is None:
                            t = _threshold_score(y_tr, s_tr)
                            assert t is not None  # m > 0 checked above
                        else:
                            k = kfun(m)
                            if k == 0:
                                acc[rule]["trivial"] += 1
                                valid = False
                            t = _order_stat_threshold(y_tr, s_tr, k)
                        ws, rec = _work_saved(y_te, s_te, t)
                        if valid:
                            acc[rule]["ws_valid"].append(ws)
                        per[rule][0].append(rec)
                        per[rule][1].append(ws)
                        acc[rule]["folds"] += 1
                        acc[rule]["folds_ok"] += rec >= R
                for rule in RULES:
                    recs, wss = per[rule]
                    acc[rule]["rec"].append(np.mean(recs))
                    acc[rule]["ws"].append(np.mean(wss))
                    acc[rule]["ds_ok"] += np.mean(recs) >= R
            for rule, a in acc.items():
                n = len(a["rec"])
                rows.append({
                    "Model (ZS)": label,
                    "Threshold rule": rule,
                    "Mean recall (%)": round(float(np.mean(a["rec"])) * 100, 1),
                    "Min dataset recall (%)": round(float(np.min(a["rec"])) * 100, 1),
                    "Datasets with mean recall >= 95%": f"{a['ds_ok']}/{n}",
                    "Folds with recall >= 95%": f"{a['folds_ok']}/{a['folds']}",
                    "Mean work saved at achieved recall (%)": round(float(np.mean(a["ws"])) * 100, 1),
                    "Mean work saved, folds with a valid threshold (%)":
                        round(float(np.mean(a["ws_valid"])) * 100, 1) if a["ws_valid"] else "",
                    "Folds with no valid threshold (screen all)":
                        "" if RULES[rule] is None else f"{a['trivial']}/{a['folds']}",
                })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)}")
    for r in rows:
        print(" | ".join(str(v) for v in r.values()))


if __name__ == "__main__":
    main()
