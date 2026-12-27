#!/usr/bin/env python3
"""Recompute every per-dataset LLM metric from the per-record score files and compare with the
reported tables (acceptance test of this artifact).

For each model x strategy x feature in data/scores/: per dataset, the 20 folds of the 10x2
stratified cross-validation are rebuilt (citation_screening.experiment._create_fold_indices, the
same seeds 0-9 as the encoder study); zero-shot / chain-of-thought records are sliced into the
folds' test halves, few-shot records already carry their (seed, fold). Each fold is scored with
citation_screening.metrics.compute_all_metrics (missing score -> neutral 0.5) and the folds are
averaged with aggregate_fold_metrics, exactly as in the experiment pipeline.

Writes results/reproduced_per_dataset.csv and compares with analysis/tables/ (matrix_core6_*,
matrix_llm12_*, summary_means). Exit code 0 only if every compared value matches.
Usage (from the artifact root): python scripts/reproduce_from_scores.py
"""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from citation_screening.metrics import aggregate_fold_metrics, compute_all_metrics  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402


def _create_fold_indices(labels, n_iterations=10, k=2):
    """Identical to citation_screening.experiment._create_fold_indices (encoder-study folds:
    StratifiedKFold, n_splits=2, shuffle, seeds 0-9); copied so this script needs no AWS/HF deps."""
    folds = []
    for seed in range(n_iterations):
        skf = StratifiedKFold(n_splits=k, random_state=seed, shuffle=True)
        for fold_idx, (tr, te) in enumerate(skf.split(np.zeros(len(labels)), labels)):
            folds.append((seed, fold_idx, tr.tolist(), te.tolist()))
    return folds


def check_folds() -> int:
    """data/folds.csv.gz must equal the folds rebuilt from the labels (abstract subset)."""
    ref = defaultdict(lambda: defaultdict(set))
    labels = defaultdict(dict)
    with gzip.open(ROOT / "data" / "folds.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            ref[r["dataset"]][(int(r["seed"]), int(r["test_fold"]))].add(int(r["record_idx"]))
            labels[r["dataset"]][int(r["record_idx"])] = int(r["label"])
    bad = 0
    for ds, folds in ref.items():
        lab = [labels[ds][i] for i in range(len(labels[ds]))]
        for seed, f, _, te in _create_fold_indices(lab):
            bad += set(te) != folds[(seed, f)]
    print(f"fold file check: {len(ref)} datasets, {bad} mismatching folds")
    return bad

LABEL = {"claude_sonnet_46": "Sonnet 4.6", "glm_5": "GLM-5", "kimi_k25": "Kimi K2.5",
         "mistral_large_3": "Mistral L3"}
STRAT = {"zero_shot": "ZS", "cot": "CoT", "few_shot_k3": "FS-3"}
METRICS = ("wss", "awss", "nwss")


def num(x):
    return None if x in ("", "None") else float(x)


def main() -> int:
    fold_bad = check_folds()
    rows = []
    for f in sorted((ROOT / "data" / "scores").glob("*.csv.gz")):
        model, strat, feat = f.name[:-7].split("__")
        by_ds = defaultdict(list)
        with gzip.open(f, "rt") as fh:
            for r in csv.DictReader(fh):
                by_ds[r["dataset"]].append(r)
        for ds, recs in by_ds.items():
            fold_metrics = []
            if strat.startswith("few_shot"):
                groups = defaultdict(list)
                for r in recs:
                    groups[(int(r["seed"]), int(r["fold_idx"]))].append(r)
                for key in sorted(groups):
                    g = sorted(groups[key], key=lambda r: int(r["record_idx"]))
                    fold_metrics.append(compute_all_metrics(
                        [int(r["label"]) for r in g], [num(r["predicted"]) for r in g],
                        scores=[num(r["score"]) for r in g]))
            else:
                recs = sorted(recs, key=lambda r: int(r["record_idx"]))
                labels = [int(r["label"]) for r in recs]
                preds = [num(r["predicted"]) for r in recs]
                scores = [num(r["score"]) for r in recs]
                for _, _, _, test in _create_fold_indices(labels):
                    fold_metrics.append(compute_all_metrics([labels[i] for i in test],
                                                            [preds[i] for i in test],
                                                            scores=[scores[i] for i in test]))
            agg = aggregate_fold_metrics(fold_metrics)["threshold"]
            rows.append({"model": model, "strategy": strat, "feature": feat, "dataset": ds.replace("/", "_"),
                         **{m: agg[f"avg_{m}_at_95"] for m in METRICS}})
        print(f"recomputed {f.name}: {len(by_ds)} datasets", flush=True)
    out = ROOT / "results" / "reproduced_per_dataset.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    bad, checked = [], 0
    tables = ROOT / "analysis" / "tables"
    rep = {(r["model"], r["strategy"], r["feature"], r["dataset"]): r for r in rows}
    for m in METRICS:  # Core-6 per-dataset matrix: zero-shot LLM columns
        mat = list(csv.reader(open(tables / f"matrix_core6_{m}.csv")))
        hdr = mat[0][1:]
        for line in mat[1:]:
            for col, val in zip(hdr, line[1:]):
                mk = next((k for k, v in LABEL.items() if col == f"{v} (ZS)"), None)
                if mk is None or val in ("", "nan"):
                    continue
                got = rep[(mk, "zero_shot", "abstract", line[0])][m]
                checked += 1
                if got is None or abs(got - float(val)) > 1e-9:
                    bad.append(f"matrix_core6_{m} {line[0]} {col}: {got} vs {val}")
    for m in METRICS:  # per-dataset matrix of all 12 LLM configurations (ZS, CoT, FS-3)
        mat = list(csv.reader(open(tables / f"matrix_llm12_{m}.csv")))
        hdr = mat[0][1:]
        for line in mat[1:]:
            for col, val in zip(hdr, line[1:]):
                mk = next(k for k, v in LABEL.items() if col.startswith(v + " ("))
                st = next(k for k, v in STRAT.items() if col.endswith(f"({v})"))
                got = rep[(mk, st, "abstract", line[0])][m]
                checked += 1
                if got is None or abs(got - float(val)) > 1e-9:
                    bad.append(f"matrix_llm12_{m} {line[0]} {col}: {got} vs {val}")
    names = {"WSS@95%": "wss", "AWSS@95%": "awss", "nWSS@95%": "nwss"}
    for r in csv.DictReader(open(tables / "summary_means.csv")):  # all-20 means, every LLM config
        mk = next((k for k, v in LABEL.items() if r["Classifier"].startswith(v + " (")), None)
        if mk is None or r["Mean (all 20)"] in ("", "n/a"):
            continue
        st = next(k for k, v in STRAT.items() if r["Classifier"].endswith(f"({v})"))
        vals = [rep[(mk, st, "abstract", ds)][names[r["Metric"]]] for (a, s, fe, ds) in rep
                if a == mk and s == st and fe == "abstract"]
        # same order of operations as statistical_analysis (mean of percentages); matters only for
        # exact half-way cases such as 40.65
        got = round(float(np.mean([v * 100 for v in vals])), 1)
        checked += 1
        if abs(got - float(r["Mean (all 20)"])) > 1e-9:
            bad.append(f"summary_means {r['Metric']} {r['Classifier']}: {got} vs {r['Mean (all 20)']}")
    print(f"\ncompared {checked} reported values: {len(bad)} mismatches")
    for b in bad[:20]:
        print("  MISMATCH", b)
    return 1 if (bad or fold_bad) else 0


if __name__ == "__main__":
    sys.exit(main())
