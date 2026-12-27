#!/usr/bin/env python3
"""Statistical analysis: Friedman tests, post-hoc comparisons, and CD diagrams.

Usage:
    python scripts/statistical_analysis.py                # Full analysis
    python scripts/statistical_analysis.py --metric wss   # WSS@95% only
    python scripts/statistical_analysis.py --alpha 0.01   # Custom significance level
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

RESULTS_DIR = Path(__file__).parent.parent / "results"
BASELINES_PATH = RESULTS_DIR / "baselines.json"
# Label-token (logprob) models are scored with the first-token label-token scorer
# (top_logprobs=20); their results live in a separate directory. Sonnet
# (self-reported score) is in results/.
SCORED_DIR = Path(__file__).parent.parent / "results_logprob"
SCORED_MODELS = {"glm_5", "kimi_k25", "mistral_large_3"}


# Chain-of-thought for the label-token models: run at max_tokens=1024 so the
# first-stage reasoning is complete.
COT1024_DIR = Path(__file__).parent.parent / "results_cot1024"


def _result_path(dataset: str, model: str, strategy: str, feature: str) -> Path:
    if model in SCORED_MODELS and strategy == "cot":
        base = COT1024_DIR
    else:
        base = SCORED_DIR if model in SCORED_MODELS else RESULTS_DIR
    return base / f"{dataset}__{model}__{strategy}__{feature}.json"
OUTPUT_DIR = Path(__file__).parent.parent / "analysis"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

DATASET_ORDER = [
    "BPA", "PFOA_PFOS", "Transgenerational", "Fluoride", "Neuropain",
    "ACEInhibitors", "ADHD", "Antihistamines", "AtypicalAntipsychotics",
    "BetaBlockers", "CalciumChannelBlockers", "Estrogens", "NSAIDs",
    "Opiods", "OralHypoglycemics", "ProtonPumpInhibitors",
    "SkeletalMuscleRelaxants", "Statins", "Triptans", "UrinaryIncontinence",
]

COHEN_DATASETS = [d for d in DATASET_ORDER if d not in
                  {"BPA", "PFOA_PFOS", "Transgenerational", "Fluoride", "Neuropain"}]

LLM_MODELS = {
    "claude_sonnet_46": "Sonnet 4.6",
    "glm_5": "GLM-5",
    "kimi_k25": "Kimi K2.5",
    "mistral_large_3": "Mistral L3",
}

STRATEGIES = {"zero_shot": "ZS", "cot": "CoT", "few_shot_k3": "FS-3"}

METRIC_MAP = {
    "wss": ("threshold", "avg_wss_at_95"),
    "awss": ("threshold", "avg_awss_at_95"),
    "nwss": ("threshold", "avg_nwss_at_95"),
}

METRIC_LABELS = {"wss": "WSS@95%", "awss": "AWSS@95%", "nwss": "nWSS@95%"}

# Datasets excluded from the *common-set* aggregation of a given metric because at
# least one classifier has no valid cell there. Reporting a mean over 20 datasets
# for some classifiers and 19 for others makes the columns non-comparable, so every
# classifier's mean and every omnibus/pairwise test for that metric uses the common
# set. The Neuropain BGE-large-A AWSS/nWSS cells published in the encoder paper are
# mathematically inconsistent with its WSS, and no
# fold-level encoder predictions are available to recompute them.
COMMON_SET_EXCLUSIONS = {
    "wss": [],
    "awss": ["Neuropain"],
    "nwss": ["Neuropain"],
}


def common_datasets(metric: str, datasets: list[str]) -> list[str]:
    excluded = set(COMMON_SET_EXCLUSIONS.get(metric, []))
    return [d for d in datasets if d not in excluded]

PREVIOUS_STUDY_LABELS = {
    "[9]": "Cohen (2006)",
    "[35]": "Matwin (2010)",
    "[11]": "Cohen (2011)",
    "[21]": "Howard (2016)",
    "[26]": "Kontonatsios (2020)",
    "[14,13]": "van Dinter (2021)",
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_baselines() -> dict:
    with open(BASELINES_PATH) as f:
        return json.load(f)


_METRIC_CACHE: dict[str, dict] = {}


def _extract_summary_fields(fpath: Path) -> dict:
    """Extract aggregate_metrics and cost_summary without loading full JSON.

    Scans the file in chunks to find these sections, avoiding loading
    multi-GB files entirely into memory.
    """
    key = str(fpath)
    if key in _METRIC_CACHE:
        return _METRIC_CACHE[key]

    size = fpath.stat().st_size
    if size < 50_000_000:  # < 50MB: safe to load fully
        data = json.loads(fpath.read_text())
        result = {
            "aggregate_metrics": data.get("aggregate_metrics", {}),
            "cost_summary": data.get("cost_summary", {}),
        }
        _METRIC_CACHE[key] = result
        return result

    # For large files, read chunks around where aggregate_metrics lives.
    # In zero-shot files it's early (~20KB); in few-shot files it's near
    # the end. Read first 200KB + last 200KB.
    result = {}
    with open(fpath, "rb") as f:
        head = f.read(200_000).decode("utf-8", errors="replace")
        f.seek(max(0, size - 200_000))
        tail = f.read().decode("utf-8", errors="replace")

    for chunk in [head, tail]:
        for field in ("aggregate_metrics", "cost_summary"):
            if field in result:
                continue
            idx = chunk.find(f'"{field}"')
            if idx == -1:
                continue
            # Find the opening brace of the value
            brace_start = chunk.find("{", idx)
            if brace_start == -1:
                continue
            # Match balanced braces
            depth = 0
            for i in range(brace_start, len(chunk)):
                if chunk[i] == "{":
                    depth += 1
                elif chunk[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            result[field] = json.loads(chunk[brace_start:i+1])
                        except json.JSONDecodeError:
                            pass
                        break

    _METRIC_CACHE[key] = result
    return result


def _get_llm_metric(model: str, strategy: str, feature: str,
                     dataset: str, metric: str) -> float | None:
    fname = _result_path(dataset, model, strategy, feature)
    if not fname.exists():
        return None
    data = _extract_summary_fields(fname)
    agg = data.get("aggregate_metrics", {})
    section, key = METRIC_MAP[metric]
    sub = agg.get(section)
    return sub.get(key) if sub else None


def _get_baseline_metric(baselines: dict, column: str,
                          dataset: str, metric: str) -> float | None:
    metric_key = f"{metric}_at_95"
    section = baselines.get(metric_key, {})
    columns = section.get("columns", [])
    if column not in columns:
        return None
    idx = columns.index(column)
    vals = section.get("datasets", {}).get(dataset)
    if vals is None or idx >= len(vals):
        return None
    return vals[idx]


def build_matrix(classifiers: dict[str, dict], datasets: list[str],
                 metric: str) -> pd.DataFrame:
    """Build a (datasets × classifiers) DataFrame.

    classifiers: {display_name: {"type": "llm"|"baseline", ...extra keys}}
    """
    baselines = load_baselines()
    data = {}
    for name, info in classifiers.items():
        vals = []
        for ds in datasets:
            if info["type"] == "llm":
                v = _get_llm_metric(info["model"], info["strategy"],
                                    info.get("feature", "abstract"), ds, metric)
            else:
                v = _get_baseline_metric(baselines, info["column"], ds, metric)
            vals.append(v)
        data[name] = vals
    return pd.DataFrame(data, index=datasets)


def _get_cost(model: str, strategy: str, feature: str = "abstract") -> float:
    """Recorded inference cost (Standard list price) summed over the 20 datasets.

    CoT for the label-token models is two-stage: the stage-2 scoring pass is run on
    the stage-1 reasoning by scripts/score_cot_results.py. The pipeline cost is
    stage-1 tokens x list price + scoring_pass_cost_usd (the stage-2 cost).
    """
    from citation_screening.inference import load_model_config
    total = 0.0
    for ds in DATASET_ORDER:
        fname = _result_path(ds, model, strategy, feature)
        if fname.exists():
            cs = _extract_summary_fields(fname).get("cost_summary", {})
            if strategy == "cot" and model in SCORED_MODELS:
                cfg = load_model_config(model)
                stage1 = (cs["total_tokens_in"] * cfg["price_per_m_input"]
                          + cs["total_tokens_out"] * cfg["price_per_m_output"]) / 1e6
                total += stage1 + cs["scoring_pass_cost_usd"]
            else:
                total += cs.get("total_cost_usd", 0)
    return total

# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def run_friedman(matrix: pd.DataFrame) -> dict:
    # Drop any dataset (row) with a missing cell so the omnibus uses complete blocks
    # (e.g. the invalid Neuropain BGE-large-A AWSS/nWSS cell is excluded -> 19 datasets).
    matrix = matrix.dropna()
    cols = [matrix[c].values for c in matrix.columns]
    stat, p = friedmanchisquare(*cols)
    k = len(matrix.columns)
    n = len(matrix)
    ranks = np.array([rankdata(-row) for row in matrix.values])
    avg_ranks = ranks.mean(axis=0)
    return {
        "chi2": stat, "p": p, "k": k, "n": n,
        "avg_ranks": dict(zip(matrix.columns, avg_ranks)),
    }


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Critical difference for Nemenyi test.

    Uses tabulated q_alpha values for the studentized range statistic.
    """
    from scipy.stats import studentized_range
    q = studentized_range.ppf(1 - alpha, k, np.inf)
    return (q / math.sqrt(2)) * math.sqrt(k * (k + 1) / (6 * n))


def pairwise_wilcoxon_holm(matrix: pd.DataFrame) -> pd.DataFrame:
    names = list(matrix.columns)
    k = len(names)
    pairs = []
    p_values = []
    for i in range(k):
        for j in range(i + 1, k):
            pair = matrix.iloc[:, [i, j]].dropna()  # drop datasets missing either value
            x = pair.iloc[:, 0].values
            y = pair.iloc[:, 1].values
            try:
                _, p = wilcoxon(x, y, alternative="two-sided")
            except ValueError:
                p = 1.0
            pairs.append((names[i], names[j]))
            p_values.append(p)

    if p_values:
        _, adjusted, _, _ = multipletests(p_values, method="holm")
    else:
        adjusted = []

    result = pd.DataFrame(np.ones((k, k)), index=names, columns=names)
    for (a, b), adj_p in zip(pairs, adjusted):
        result.loc[a, b] = adj_p
        result.loc[b, a] = adj_p
    np.fill_diagonal(result.values, 1.0)
    return result

# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------

def cohens_d_paired(x: np.ndarray, y: np.ndarray) -> float:
    diff = x - y
    return diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    n_concordant = sum(1 for xi in x for yi in y if xi > yi)
    n_discordant = sum(1 for xi in x for yi in y if xi < yi)
    n = len(x) * len(y)
    return (n_concordant - n_discordant) / n if n > 0 else 0.0


def effect_size_label(d: float) -> str:
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    return "large"

# ---------------------------------------------------------------------------
# Critical difference diagram
# ---------------------------------------------------------------------------

def _find_cliques(avg_ranks: np.ndarray, cd: float) -> list[tuple[int, int]]:
    """Find groups of classifiers whose pairwise rank differences are all < cd."""
    k = len(avg_ranks)
    order = np.argsort(avg_ranks)
    cliques = []
    for i in range(k):
        for j in range(i + 1, k):
            if avg_ranks[order[j]] - avg_ranks[order[i]] < cd:
                in_existing = False
                for ci, (start, end) in enumerate(cliques):
                    if start <= i and j <= end:
                        in_existing = True
                        break
                    if start <= i and end < j:
                        if avg_ranks[order[j]] - avg_ranks[order[start]] < cd:
                            cliques[ci] = (start, j)
                            in_existing = True
                            break
                if not in_existing:
                    cliques.append((i, j))
    # Convert to rank-space indices
    return [(order[s], order[e]) for s, e in cliques]


def plot_cd_diagram(avg_ranks: dict, cd: float, alpha: float = 0.05,
                    title: str = "", filepath: str | None = None,
                    width: float = 8.0):
    """Draw a Demsar-style critical difference diagram."""
    rcParams["font.family"] = "serif"
    rcParams["font.size"] = 10

    names = list(avg_ranks.keys())
    ranks = np.array(list(avg_ranks.values()))
    k = len(names)

    sorted_idx = np.argsort(ranks)
    sorted_names = [names[i] for i in sorted_idx]
    sorted_ranks = ranks[sorted_idx]

    lowv = math.floor(min(sorted_ranks))
    highv = math.ceil(max(sorted_ranks))
    if highv - lowv < 2:
        highv = lowv + 2

    textspace = max(len(n) for n in names) * 0.065 + 0.5
    cline = 0.4
    fig_height = 0.35 * k + 1.2

    fig, ax = plt.subplots(1, 1, figsize=(width, fig_height))
    ax.set_axis_off()

    scalewidth = width - 2 * textspace

    def _rankpos(rank):
        return textspace + (rank - lowv) / (highv - lowv) * scalewidth

    # Axis line
    ax.plot([_rankpos(lowv), _rankpos(highv)], [cline, cline],
            color="black", linewidth=1.0)
    for tick in range(lowv, highv + 1):
        ax.plot([_rankpos(tick), _rankpos(tick)],
                [cline - 0.05, cline + 0.05], color="black", linewidth=1.0)
        ax.text(_rankpos(tick), cline - 0.12, str(tick),
                ha="center", va="top", fontsize=9)

    # CD bracket
    cd_x = _rankpos(lowv)
    cd_end = _rankpos(lowv + cd)
    bracket_y = cline + 0.18
    ax.plot([cd_x, cd_end], [bracket_y, bracket_y], color="black", linewidth=2.5)
    ax.plot([cd_x, cd_x], [bracket_y - 0.04, bracket_y + 0.04],
            color="black", linewidth=2.5)
    ax.plot([cd_end, cd_end], [bracket_y - 0.04, bracket_y + 0.04],
            color="black", linewidth=2.5)
    ax.text((cd_x + cd_end) / 2, bracket_y + 0.06, f"CD={cd:.2f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Split classifiers: top half (better ranks) and bottom half
    n_top = (k + 1) // 2
    top_indices = list(range(n_top))
    bottom_indices = list(range(n_top, k))

    line_spacing = 0.28
    for pos, idx in enumerate(top_indices):
        y = cline + 0.35 + pos * line_spacing
        x = _rankpos(sorted_ranks[idx])
        ax.plot([x, x], [cline, y], color="black", linewidth=0.8)
        ax.text(textspace - 0.1, y, sorted_names[idx],
                ha="right", va="center", fontsize=9)
        ax.plot([textspace - 0.05, x], [y, y], color="black", linewidth=0.8)

    for pos, idx in enumerate(bottom_indices):
        y = cline - 0.35 - pos * line_spacing
        x = _rankpos(sorted_ranks[idx])
        ax.plot([x, x], [cline, y], color="black", linewidth=0.8)
        ax.text(textspace - 0.1, y, sorted_names[idx],
                ha="right", va="center", fontsize=9)
        ax.plot([textspace - 0.05, x], [y, y], color="black", linewidth=0.8)

    # Cliques (non-significant groups)
    cliques = _find_cliques(sorted_ranks, cd)
    clique_y_top = cline + 0.35 + len(top_indices) * line_spacing + 0.1
    for ci, (s, e) in enumerate(cliques):
        y = clique_y_top + ci * 0.12
        ax.plot([_rankpos(sorted_ranks[s]), _rankpos(sorted_ranks[e])],
                [y, y], color="black", linewidth=3.0, solid_capstyle="round")

    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

    y_min = cline - 0.35 - max(0, len(bottom_indices) - 1) * line_spacing - 0.3
    y_max = clique_y_top + len(cliques) * 0.12 + 0.3
    ax.set_xlim(0, width)
    ax.set_ylim(y_min, y_max)

    plt.tight_layout()
    if filepath:
        for ext in [".pdf", ".png"]:
            fig.savefig(filepath + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Cost-effectiveness plot
# ---------------------------------------------------------------------------

def plot_pareto(costs: dict, performances: dict,
                filepath: str | None = None):
    """Plot WSS@95% vs deployment cost per 1,000 papers with Pareto frontier."""
    rcParams["font.family"] = "serif"
    rcParams["font.size"] = 10

    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(costs.keys())
    xs = [costs[n] for n in names]
    ys = [performances[n] for n in names]

    ax.scatter(xs, ys, s=60, zorder=5, color="steelblue", edgecolors="black", linewidth=0.5)
    # label offsets (points): default above-right; a few moved to avoid overlaps with each other,
    # the frontier line and the plot edge
    offsets = {"Mistral L3 (ZS)": (6, -11, "left"), "Sonnet 4.6 (ZS)": (-7, 4, "right"),
               "Sonnet 4.6 (FS-3)": (0, 7, "center"), "Sonnet 4.6 (CoT)": (-6, -12, "right")}
    for name, x, y in zip(names, xs, ys):
        dx, dy, ha = offsets.get(name, (5, 5, "left"))
        ax.annotate(name, (x, y), textcoords="offset points",
                    xytext=(dx, dy), fontsize=7.5, ha=ha)

    # Pareto frontier
    points = sorted(zip(xs, ys, names), key=lambda p: p[0])
    pareto_x, pareto_y = [], []
    best_y = -1
    for x, y, _ in points:
        if y > best_y:
            pareto_x.append(x)
            pareto_y.append(y)
            best_y = y
    if len(pareto_x) > 1:
        ax.step(pareto_x, pareto_y, where="post", color="red",
                linewidth=1.5, linestyle="--", alpha=0.7, label="Pareto frontier")
        ax.legend(fontsize=8)

    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.25, 12)
    ax.set_xlabel("Cost per 1,000 papers (USD, log scale)")
    ax.set_ylabel("Mean WSS@95%")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if filepath:
        for ext in [".pdf", ".png"]:
            fig.savefig(filepath + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Classifier definitions
# ---------------------------------------------------------------------------

def core6_classifiers() -> dict:
    return {
        "Sonnet 4.6 (ZS)": {"type": "llm", "model": "claude_sonnet_46", "strategy": "zero_shot"},
        "GLM-5 (ZS)": {"type": "llm", "model": "glm_5", "strategy": "zero_shot"},
        "Kimi K2.5 (ZS)": {"type": "llm", "model": "kimi_k25", "strategy": "zero_shot"},
        "Mistral L3 (ZS)": {"type": "llm", "model": "mistral_large_3", "strategy": "zero_shot"},
        "SciBERT-A": {"type": "baseline", "column": "SciBERT-A"},
        "BGE-large-A": {"type": "baseline", "column": "BGE-large-A"},
    }


def full14_classifiers() -> dict:
    c = {}
    for model_key, label in LLM_MODELS.items():
        c[f"{label} (ZS)"] = {"type": "llm", "model": model_key, "strategy": "zero_shot"}
    for col in ["SciBERT-T", "SciBERT-A", "BGE-large-T", "BGE-large-A"]:
        c[col] = {"type": "baseline", "column": col}
    for col, label in PREVIOUS_STUDY_LABELS.items():
        c[label] = {"type": "baseline", "column": col}
    return c


def strategy_classifiers(model_key: str) -> dict:
    label = LLM_MODELS[model_key]
    return {
        f"{label} (ZS)": {"type": "llm", "model": model_key, "strategy": "zero_shot"},
        f"{label} (CoT)": {"type": "llm", "model": model_key, "strategy": "cot"},
        f"{label} (FS-3)": {"type": "llm", "model": model_key, "strategy": "few_shot_k3"},
    }

# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run_analysis(metrics: list[str], alpha: float = 0.05):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    mean_rows: list[dict] = []

    for metric in metrics:
        label = METRIC_LABELS[metric]
        print(f"\n{'='*70}")
        print(f"  {label}")
        print(f"{'='*70}")

        # ---- Analysis 1: Core 6 ----
        print(f"\n--- Analysis 1: Core 6 Comparison ({label}) ---")
        matrix = build_matrix(core6_classifiers(), DATASET_ORDER, metric)
        matrix.to_csv(TABLES_DIR / f"matrix_core6_{metric}.csv")

        # Common-set means: every classifier averaged over the same datasets, so the
        # columns of the summary table are comparable. The all-20 means are kept as a
        # separate column, never mixed with the common-set ones. Covers every row of
        # the summary table (all 12 LLM configurations + both encoders), not just Core 6.
        common = common_datasets(metric, DATASET_ORDER)
        matrix_common = matrix.loc[common]

        summary_cls = {}
        for model_key in LLM_MODELS:
            summary_cls.update(strategy_classifiers(model_key))
        summary_cls["SciBERT-A"] = {"type": "baseline", "column": "SciBERT-A"}
        summary_cls["BGE-large-A"] = {"type": "baseline", "column": "BGE-large-A"}
        summary_matrix = build_matrix(summary_cls, DATASET_ORDER, metric)
        for name in summary_matrix.columns:
            col = summary_matrix[name]
            complete_20 = bool(col.notna().all())
            mean_rows.append({
                "Metric": label,
                "Classifier": name,
                "n datasets (common)": len(common),
                "Mean (common set)": f"{summary_matrix.loc[common, name].mean() * 100:.1f}",
                "Mean (all 20)": f"{col.mean() * 100:.1f}" if complete_20 else "n/a",
            })
        if len(common) < len(DATASET_ORDER):
            print(f"  Common set: {len(common)} datasets "
                  f"(excluded: {', '.join(COMMON_SET_EXCLUSIONS[metric])})")

        result = run_friedman(matrix)
        print(f"  Friedman chi2={result['chi2']:.2f}, p={result['p']:.2e}, k={result['k']}, N={result['n']}")
        print(f"  Average ranks:")
        for name, rank in sorted(result["avg_ranks"].items(), key=lambda x: x[1]):
            print(f"    {rank:.2f}  {name}")

        cd = nemenyi_cd(result["k"], result["n"], alpha)
        print(f"  Nemenyi CD (alpha={alpha}): {cd:.3f}")

        sig_pairs = []
        for i, n1 in enumerate(result["avg_ranks"]):
            for n2 in list(result["avg_ranks"])[i+1:]:
                diff = abs(result["avg_ranks"][n1] - result["avg_ranks"][n2])
                if diff > cd:
                    sig_pairs.append((n1, n2, diff))
        if sig_pairs:
            print(f"  Significant pairwise differences (|rank diff| > CD):")
            for n1, n2, diff in sig_pairs:
                print(f"    {n1} vs {n2}: {diff:.2f}")
        else:
            print(f"  No significant pairwise differences found")

        # Pairwise tests on the common set too: a per-pair dropna would give some
        # pairs 20 datasets and others 19 within the same corrected family.
        pw = pairwise_wilcoxon_holm(matrix_common)
        pw.to_csv(TABLES_DIR / f"pairwise_wilcoxon_core6_{metric}.csv")
        print(f"\n  Wilcoxon-Holm pairwise p-values (significant at {alpha}):")
        names = list(pw.columns)
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                p = pw.iloc[i, j]
                sig = "*" if p < alpha else " "
                print(f"    {sig} {names[i]:>20} vs {names[j]:<20}: p={p:.4f}")

        plot_cd_diagram(
            result["avg_ranks"], cd, alpha,
            title=f"Critical Difference Diagram — {label} (Core 6, N={result['n']})",
            filepath=str(FIGURES_DIR / f"cd_core6_{metric}"),
        )
        print(f"  CD diagram saved: analysis/figures/cd_core6_{metric}.pdf")

        all_results.append({
            "comparison": "core6", "metric": metric,
            "friedman_chi2": result["chi2"], "friedman_p": result["p"],
            "nemenyi_cd": cd, "avg_ranks": result["avg_ranks"],
        })

        # ---- Analysis 2: Full 14 on 15 Cohen datasets ----
        if metric == "wss":
            print(f"\n--- Analysis 2: Full 14 Comparison ({label}, 15 Cohen datasets) ---")
            full14 = full14_classifiers()
            matrix14 = build_matrix(full14, COHEN_DATASETS, metric)
            matrix14 = matrix14.dropna(axis=1, how="any")
            matrix14.to_csv(TABLES_DIR / f"matrix_full14_{metric}.csv")

            if matrix14.shape[1] >= 3:
                result14 = run_friedman(matrix14)
                cd14 = nemenyi_cd(result14["k"], result14["n"], alpha)
                print(f"  Classifiers with complete data: {matrix14.shape[1]}")
                print(f"  Friedman chi2={result14['chi2']:.2f}, p={result14['p']:.2e}")
                print(f"  Nemenyi CD: {cd14:.3f}")
                print(f"  Average ranks:")
                for name, rank in sorted(result14["avg_ranks"].items(), key=lambda x: x[1]):
                    print(f"    {rank:.2f}  {name}")

                plot_cd_diagram(
                    result14["avg_ranks"], cd14, alpha,
                    title=f"Critical Difference Diagram — {label} (Full comparison, 15 Cohen datasets)",
                    filepath=str(FIGURES_DIR / f"cd_full14_{metric}"),
                    width=12.0,
                )
                print(f"  CD diagram saved: analysis/figures/cd_full14_{metric}.pdf")

                all_results.append({
                    "comparison": "full14_cohen", "metric": metric,
                    "friedman_chi2": result14["chi2"], "friedman_p": result14["p"],
                    "nemenyi_cd": cd14, "n_classifiers": matrix14.shape[1],
                })

        # ---- Analysis 3: Strategy comparison per model ----
        print(f"\n--- Analysis 3: Strategy Comparison ({label}) ---")
        for model_key in LLM_MODELS:
            model_label = LLM_MODELS[model_key]
            strat_cls = strategy_classifiers(model_key)
            strat_matrix = build_matrix(strat_cls, DATASET_ORDER, metric)
            if strat_matrix.isna().any().any():
                print(f"  {model_label}: missing data, skipping")
                continue

            strat_result = run_friedman(strat_matrix)
            sig = "*" if strat_result["p"] < alpha else " "
            ranks_str = ", ".join(f"{n}={r:.2f}" for n, r in
                                  sorted(strat_result["avg_ranks"].items(), key=lambda x: x[1]))
            print(f"  {sig} {model_label}: chi2={strat_result['chi2']:.2f}, "
                  f"p={strat_result['p']:.4f} — ranks: {ranks_str}")

            if strat_result["p"] < alpha:
                strat_names = list(strat_matrix.columns)
                for i in range(len(strat_names)):
                    for j in range(i+1, len(strat_names)):
                        x = strat_matrix.iloc[:, i].values
                        y = strat_matrix.iloc[:, j].values
                        try:
                            _, p = wilcoxon(x, y)
                        except ValueError:
                            p = 1.0
                        sig_mark = "*" if p < alpha else " "
                        print(f"      {sig_mark} {strat_names[i]} vs {strat_names[j]}: p={p:.4f}")

    # ---- Analysis 4: Effect sizes (WSS@95 only) ----
    print(f"\n{'='*70}")
    print(f"  Effect Sizes (WSS@95%)")
    print(f"{'='*70}")

    matrix_wss = build_matrix(core6_classifiers(), DATASET_ORDER, "wss")
    effect_rows = []

    # Headline comparison on all three metrics, each over its own common set, so the
    # rows of the headline table summarise the same datasets within a metric.
    headline_rows = []
    for metric in ("wss", "awss", "nwss"):
        hm = build_matrix(core6_classifiers(), common_datasets(metric, DATASET_ORDER),
                          metric)
        x = hm["Sonnet 4.6 (ZS)"].to_numpy(dtype=float)
        y = hm["SciBERT-A"].to_numpy(dtype=float)
        hp = pairwise_wilcoxon_holm(hm).loc["Sonnet 4.6 (ZS)", "SciBERT-A"]
        d = cohens_d_paired(x, y)
        headline_rows.append({
            "Metric": METRIC_LABELS[metric],
            "n datasets": len(hm),
            "Sonnet 4.6 ZS": f"{x.mean() * 100:.1f}",
            "SciBERT-A": f"{y.mean() * 100:.1f}",
            "Wilcoxon p (Holm)": f"{float(hp):.3f}",
            "Cohen's d": f"{d:+.3f}",
            "d magnitude": effect_size_label(d),
        })
    pd.DataFrame(headline_rows).to_csv(TABLES_DIR / "headline_comparison.csv",
                                       index=False)
    print("\n  Headline comparison (common set per metric):")
    for r in headline_rows:
        print(f"    {r['Metric']:<10} N={r['n datasets']}  "
              f"Sonnet {r['Sonnet 4.6 ZS']}% vs SciBERT-A {r['SciBERT-A']}%  "
              f"p={r['Wilcoxon p (Holm)']}  d={r.get("Cohen's d")} ({r['d magnitude']})")

    comparisons = [
        ("Sonnet 4.6 (ZS)", "SciBERT-A"),
        ("Sonnet 4.6 (ZS)", "BGE-large-A"),
        ("Kimi K2.5 (ZS)", "SciBERT-A"),
        ("GLM-5 (ZS)", "SciBERT-A"),
    ]
    for a, b in comparisons:
        x = matrix_wss[a].values
        y = matrix_wss[b].values
        d = cohens_d_paired(x, y)
        delta = cliffs_delta(x, y)
        mean_diff = (x - y).mean()
        effect_rows.append({
            "Comparison": f"{a} vs {b}",
            "Mean diff": f"{mean_diff:+.3f}",
            "Cohen's d": f"{d:+.3f}",
            "d magnitude": effect_size_label(d),
            "Cliff's delta": f"{delta:+.3f}",
        })
        print(f"  {a} vs {b}: mean_diff={mean_diff:+.3f}, "
              f"Cohen's d={d:+.3f} ({effect_size_label(d)}), "
              f"Cliff's delta={delta:+.3f}")

    # ZS vs CoT per model
    print(f"\n  Strategy effect sizes (ZS vs CoT):")
    for model_key, model_label in LLM_MODELS.items():
        zs = np.array([_get_llm_metric(model_key, "zero_shot", "abstract", ds, "wss") or 0
                        for ds in DATASET_ORDER])
        cot = np.array([_get_llm_metric(model_key, "cot", "abstract", ds, "wss") or 0
                         for ds in DATASET_ORDER])
        d = cohens_d_paired(zs, cot)
        mean_diff = (zs - cot).mean()
        effect_rows.append({
            "Comparison": f"{model_label} ZS vs CoT",
            "Mean diff": f"{mean_diff:+.3f}",
            "Cohen's d": f"{d:+.3f}",
            "d magnitude": effect_size_label(d),
            "Cliff's delta": f"{cliffs_delta(zs, cot):+.3f}",
        })
        print(f"    {model_label}: mean_diff={mean_diff:+.3f}, "
              f"Cohen's d={d:+.3f} ({effect_size_label(d)})")

    pd.DataFrame(effect_rows).to_csv(TABLES_DIR / "effect_sizes.csv", index=False)

    # ---- Analysis 5: Title vs Abstract ----
    print(f"\n{'='*70}")
    print(f"  Title vs Abstract (Kimi K2.5 ZS)")
    print(f"{'='*70}")

    title_cls = {
        "Kimi K2.5 (abstract)": {"type": "llm", "model": "kimi_k25",
                                  "strategy": "zero_shot", "feature": "abstract"},
        "Kimi K2.5 (title)": {"type": "llm", "model": "kimi_k25",
                               "strategy": "zero_shot", "feature": "title"},
    }
    for metric in metrics:
        label = METRIC_LABELS[metric]
        tm = build_matrix(title_cls, DATASET_ORDER, metric)
        abstract_vals = tm.iloc[:, 0].values
        title_vals = tm.iloc[:, 1].values
        mean_diff = (abstract_vals - title_vals).mean()
        try:
            _, p = wilcoxon(abstract_vals, title_vals)
        except ValueError:
            p = 1.0
        d = cohens_d_paired(abstract_vals, title_vals)
        sig = "*" if p < alpha else " "
        print(f"  {sig} {label}: abstract={abstract_vals.mean():.3f}, "
              f"title={title_vals.mean():.3f}, diff={mean_diff:+.3f}, "
              f"Wilcoxon p={p:.4f}, Cohen's d={d:+.3f}")

    # ---- Analysis 6: Cost-effectiveness ----
    print(f"\n{'='*70}")
    print(f"  Cost-Effectiveness")
    print(f"{'='*70}")

    matrix_wss = build_matrix(core6_classifiers(), DATASET_ORDER, "wss")
    costs = {}
    performances = {}
    cost_rows = []

    # Total papers screened across all 20 datasets (one inference per paper for ZS/CoT).
    # In the 10x2 CV, FS-3 scores each paper once per seed = 10 times (each paper is in
    # the test half of exactly one of the two folds per seed); the empirical FS-3/ZS call
    # ratio is 10.0x. Deployment fixes the example set once and scores each paper once, so
    # the deployment cost is the experimental cost divided by this 10x CV overhead.
    TOTAL_PAPERS = 108_717
    FS3_CV_MULTIPLIER = 10  # CV scoring overhead for FS-3 (10 seeds); 1 for ZS/CoT

    for model_key, model_label in LLM_MODELS.items():
        for strat_key, strat_label in STRATEGIES.items():
            name = f"{model_label} ({strat_label})"
            experimental_cost = _get_cost(model_key, strat_key)
            if experimental_cost == 0:
                continue
            divisor = FS3_CV_MULTIPLIER if strat_key == "few_shot_k3" else 1
            cost_per_1k = experimental_cost / divisor / TOTAL_PAPERS * 1000       # deployment
            exp_cost_per_1k = experimental_cost / TOTAL_PAPERS * 1000             # as-run (CV)

            perf_vals = [_get_llm_metric(model_key, strat_key, "abstract", ds, "wss") or 0
                         for ds in DATASET_ORDER]
            mean_perf = np.mean(perf_vals)
            costs[name] = cost_per_1k
            performances[name] = mean_perf
            cost_rows.append({
                "Classifier": name,
                "$/1K papers (deployment)": f"{cost_per_1k:.2f}",
                "$/1K papers (experimental)": f"{exp_cost_per_1k:.2f}",
                "Mean WSS@95%": f"{mean_perf:.3f}",
            })
            print(f"  {name}: deploy ${cost_per_1k:.2f} / exp ${exp_cost_per_1k:.2f} per 1K, WSS@95={mean_perf:.1%}")

    pd.DataFrame(cost_rows).to_csv(TABLES_DIR / "cost_effectiveness.csv", index=False)

    if costs:
        plot_pareto(costs, performances,
                    filepath=str(FIGURES_DIR / "cost_pareto"))
        print(f"  Pareto plot saved: analysis/figures/cost_pareto.pdf")

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"  Summary of Friedman Tests")
    print(f"{'='*70}")
    summary_rows = []
    for r in all_results:
        sig = "Yes" if r["friedman_p"] < alpha else "No"
        summary_rows.append({
            "Comparison": r["comparison"],
            "Metric": METRIC_LABELS[r["metric"]],
            "Chi-squared": f"{r['friedman_chi2']:.2f}",
            "p-value": f"{r['friedman_p']:.2e}",
            "Significant": sig,
            "CD": f"{r['nemenyi_cd']:.3f}" if "nemenyi_cd" in r else "",
        })
        print(f"  {r['comparison']:>15} {METRIC_LABELS[r['metric']]:<10}: "
              f"chi2={r['friedman_chi2']:>7.2f}, p={r['friedman_p']:.2e} {sig}")

    pd.DataFrame(summary_rows).to_csv(TABLES_DIR / "friedman_summary.csv", index=False)

    if mean_rows:
        pd.DataFrame(mean_rows).to_csv(TABLES_DIR / "summary_means.csv", index=False)
        print(f"\n  Common-set means written to summary_means.csv")

    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis")
    parser.add_argument("--metric", choices=["wss", "awss", "nwss", "all"],
                        default="all")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    metrics = ["wss", "awss", "nwss"] if args.metric == "all" else [args.metric]
    run_analysis(metrics, args.alpha)


if __name__ == "__main__":
    main()
