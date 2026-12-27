#!/usr/bin/env python3
"""Within-model strategy statistics (source for the within-model strategy table).

Per model (all four LLMs), over the 20 datasets, WSS@95%:
  - mean ZS / CoT / FS-3 (statistical_analysis.build_matrix, i.e. the same values
    as every other table)
  - Friedman test over the three strategies
  - pairwise two-sided Wilcoxon signed-rank tests ZS-CoT, ZS-FS3, CoT-FS3, raw and
    Holm-adjusted within the model's family of three (the family stated in the paper)
  - paired Cohen's d (statistical_analysis.cohens_d_paired) for ZS vs CoT and
    FS-3 vs ZS
For the three label-token models also the seed-level FS-3 - ZS difference: per seed,
the mean over datasets of (mean of that seed's two FS-3 folds - mean of the same two
ZS folds), with a 95% paired t-interval over the 10 seeds. Sonnet's seed interval is
not reported in the paper and is not computed here.
Writes analysis/tables/strategy_stats.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, t as tdist, wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import statistical_analysis as sa  # noqa: E402

OUT = ROOT / "analysis" / "tables" / "strategy_stats.csv"
FOLD_CACHE = ROOT / "analysis" / "tables" / "strategy_fold_wss.json"  # derived, re-buildable


def seed_folds(model: str, strategy: str) -> dict:
    """{dataset: {"seed_fold": wss}} from the label-token result files (cached)."""
    cache = json.load(open(FOLD_CACHE)) if FOLD_CACHE.exists() else {}
    key = f"{model}|{strategy}"
    if key not in cache:
        cache[key] = {}
        for ds in sa.DATASET_ORDER:
            d = json.load(open(sa._result_path(ds, model, strategy, "abstract")))
            cache[key][ds] = {f"{f['seed']}_{f['fold_idx']}":
                              f["metrics"]["threshold_metrics"]["wss_at_95"]
                              for f in d["fold_results"]}
            print(f"  folds cached {key} {ds}", flush=True)
        FOLD_CACHE.write_text(json.dumps(cache))
    return cache[key]


def seed_interval(model: str) -> tuple[float, float, float]:
    F, Z = seed_folds(model, "few_shot_k3"), seed_folds(model, "zero_shot")
    diffs = []
    for seed in range(10):
        per = []
        for ds in sa.DATASET_ORDER:
            f = [F[ds][k] for k in (f"{seed}_0", f"{seed}_1") if F[ds].get(k) is not None]
            z = [Z[ds][k] for k in (f"{seed}_0", f"{seed}_1") if Z[ds].get(k) is not None]
            per.append(np.mean(f) - np.mean(z))
        diffs.append(np.mean(per) * 100)
    x = np.array(diffs)
    h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def main() -> None:
    rows = []
    for mk, label in sa.LLM_MODELS.items():
        mat = sa.build_matrix(sa.strategy_classifiers(mk), sa.DATASET_ORDER, "wss") * 100
        zs, cot, fs = (mat.iloc[:, i].values for i in range(3))
        raw = {"ZS_CoT": wilcoxon(zs, cot).pvalue, "ZS_FS3": wilcoxon(zs, fs).pvalue,
               "CoT_FS3": wilcoxon(cot, fs).pvalue}
        holm = dict(zip(raw, multipletests(list(raw.values()), method="holm")[1]))
        row = {"model": label, "ZS": round(zs.mean(), 1), "CoT": round(cot.mean(), 1),
               "FS3": round(fs.mean(), 1),
               "friedman_chi2": round(friedmanchisquare(zs, cot, fs).statistic, 2),
               "friedman_p": friedmanchisquare(zs, cot, fs).pvalue}
        for k in raw:
            row[f"p_raw_{k}"] = raw[k]
            row[f"p_holm_{k}"] = holm[k]
        row["d_ZS_vs_CoT"] = round(sa.cohens_d_paired(zs, cot), 2)
        row["d_FS3_vs_ZS"] = round(sa.cohens_d_paired(fs, zs), 2)
        row["delta_FS3_minus_ZS"] = round((fs - zs).mean(), 2)
        row["delta_ZS_minus_CoT"] = round((zs - cot).mean(), 2)
        if mk in sa.SCORED_MODELS:
            mu, lo, hi = seed_interval(mk)
            row.update(seed_diff=round(mu, 2), seed_t_lo=round(lo, 2), seed_t_hi=round(hi, 2))
        else:
            row.update(seed_diff="", seed_t_lo="", seed_t_hi="")
        rows.append(row)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
