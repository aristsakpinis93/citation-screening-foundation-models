#!/usr/bin/env python3
"""Correlate protocol-divergence severity with the per-dataset LLM-encoder margin.

Computes the association reported in the paper (criteria-fidelity analysis):

    Spearman rho = -0.419, exact permutation p = 0.121, n = 15
    (leave-one-out rho between -0.59 and -0.29)

Question: on the 15 Cohen datasets whose original protocols were read in full, does the
severity of the methodological filters (minimum duration, study design) that the original
protocol imposes and our criteria omit predict how much better the fine-tuned encoders do
than the zero-shot LLMs? A negative rho means the encoders' advantage grows where our
criteria diverge most from the protocol.

Margin: best of the four zero-shot LLMs minus best of SciBERT-A and BGE-large-A, WSS@95%
in percentage points, from analysis/tables/matrix_core6_wss.csv.

Coding: the OMIT table below is the authors' coding, read from the chapter of each
protocol that carries the eligibility rules (usually Methods, "Study Selection"; the
Introduction for ADHD and Atypical Antipsychotics). Each entry cites the protocol text it
rests on. The coding was done without blinding to the per-dataset results and without a
second rater.

Usage (from the repository root):
    python scripts/criteria_divergence_correlation.py
    python scripts/criteria_divergence_correlation.py --selftest
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Per-dataset severity of the methodological filter present in the ORIGINAL protocol and
# absent from our criteria, scored on two dimensions as (duration, design):
#   1.0  protocol imposes the filter across the board; our criteria omit it entirely
#   0.5  protocol imposes it for a subset of outcomes/designs only
#   0.0  protocol imposes no such filter, so there is nothing to omit
# Severity = duration + design, range 0.0-2.0. Language restrictions are NOT scored: they
# are a divergence (see the criteria audit table in the paper) but not a methodological
# one, and folding them in would double-count the English-only clause that nearly every
# DERP report shares.
#
# Covers all 15 Cohen datasets. The 3 audited SWIFT datasets are excluded because their
# divergences are scope/outcome-family mismatches, not duration/design filters, so they
# are not commensurable on this scale. BPA and Neuropain have no locatable source document.
OMIT: dict[str, tuple[float, float]] = {
    # >=4wk minimum omitted; efficacy restricted to controlled trials vs our "prospective cohort"
    "ProtonPumpInhibitors": (1.0, 1.0),
    # Methods (/books/n/oh/A10/) sets NO minimum duration; efficacy limited to double-blind RCT/SR
    "OralHypoglycemics": (0.0, 1.0),
    # <4wk excluded; prospective cohorts admitted for harms only, we admit them for efficacy
    "Statins": (1.0, 0.5),
    # minimum duration applied to angina outcomes only; efficacy restricted to controlled trials
    "CalciumChannelBlockers": (0.5, 1.0),
    # 6wk minimum applied to observational harms studies only; efficacy = controlled clinical trials
    "UrinaryIncontinence": (0.5, 1.0),
    # protocol: "no lower limit on the length of follow-up"; designs enumerated but include
    # large high-quality observational studies, so only a partial design filter
    "SkeletalMuscleRelaxants": (0.0, 0.5),
    # protocol states no minimum duration; designs specified for efficacy
    "Triptans": (0.0, 0.5),
    # protocol: "Studies of any duration of follow-up were included", and any design admitted
    # for safety outcomes. Our criteria are NARROWER here, so no protocol filter is omitted.
    "Antihistamines": (0.0, 0.0),
    # /books/n/nsaids/A22/: RCTs "limited to only those of at least 4 weeks' duration" -- a
    # blanket duration floor we omit entirely. Design restricted to coxib-vs-NSAID or
    # NSAID-vs-NSAID comparisons; we admit prospective cohorts and single-agent studies.
    "NSAIDs": (1.0, 1.0),
    # /books/n/bb/A9/: duration floor applies to ONE population only ("stable angina patients
    # with duration of 2 months or longer") -> 0.5. Efficacy = RCTs + good-quality systematic
    # reviews, observational admitted only for effectiveness/safety; we admit cohorts throughout.
    "BetaBlockers": (0.5, 1.0),
    # /books/n/hrt/methods/: no minimum duration stated -> 0.0. Design = "English-language
    # randomized controlled trials and systematic evidence reviews"; we additionally admit
    # prospective cohorts, and the protocol's systematic-review recency rule (searches 2004+)
    # is a partial further design restriction we omit.
    "Estrogens": (0.0, 1.0),
    # /books/n/adhd/A44/: no minimum duration -> 0.0. Designs = "Controlled clinical trials and
    # good-quality systematic reviews" plus observational studies only where they carry
    # functional or adverse-event outcomes; our blanket "prospective cohort study" is broader,
    # but the protocol does admit observational designs, so partial.
    "ADHD": (0.0, 0.5),
    # /books/n/opioids/methods/: "no lower limit on the length of followup" -> 0.0, though
    # single-dose studies are excluded (a partial duration-like filter we omit; scored under
    # design since it is a study-type rather than a follow-up threshold). Three enumerated
    # design clauses, observational admitted for adverse events.
    "Opiods": (0.0, 0.5),
    # /books/n/antipsych/introduction/: duration rule applies only to before-after and
    # single-arm extension studies ("included only if follow up was longer than 2 years")
    # -> 0.5. Design rules differ per outcome type and are extensive; our criteria collapse
    # them to one "large prospective observational study" clause.
    "AtypicalAntipsychotics": (0.5, 1.0),
    # /books/n/acei10/methods/: "No [minimum duration] is specified anywhere in the inclusion
    # criteria" -> 0.0. Design heavily restricted: RCTs/CCTs/good systematic reviews, class-effect
    # trials rejected, observational only for major harms and only above sample-size thresholds;
    # our criteria admit case-control and cohort studies generally.
    "ACEInhibitors": (0.0, 1.0),
}

# (matrix filename, zero-shot LLM columns, encoder columns)
MATRIX = "matrix_core6_wss.csv"
LLM_COLS = ["Sonnet 4.6 (ZS)", "GLM-5 (ZS)", "Kimi K2.5 (ZS)", "Mistral L3 (ZS)"]
ENC_COLS = ["SciBERT-A", "BGE-large-A"]


def load_matrix(path: Path) -> dict[str, dict[str, str]]:
    with path.open() as fh:
        reader = csv.reader(fh)
        header = next(reader)
        return {row[0]: dict(zip(header[1:], row[1:])) for row in reader if row and row[0]}


def as_float(value: str | None) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def best(row: dict[str, str], columns: list[str]) -> float:
    values = [v for v in (as_float(row.get(c)) for c in columns) if v is not None]
    if not values:
        raise ValueError(f"no usable values among {columns}")
    return max(values)


def rank(values: list[float]) -> list[float]:
    """Average ranks, ties shared -- the tie handling matters here (severity has many)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = math.sqrt(
        sum((rx[i] - mx) ** 2 for i in range(n)) * sum((ry[i] - my) ** 2 for i in range(n))
    )
    return num / den if den else float("nan")


def exact_permutation_p(xs: list[float], ys: list[float], rho: float) -> tuple[float, int]:
    """Two-sided exact permutation p-value, computed by dynamic programming rather than by
    enumerating permutations.

    Why DP and not enumeration: n=15 would need 15! = 1.3e12 permutations. But the severity
    scale is heavily tied (values 0.0/0.5/1.0/1.5/2.0), and the permutation distribution of
    Spearman's rho depends only on which y-ranks receive which x-rank value. Writing
    S = sum_i rx[i]*ry[i], every other term in the Pearson-on-ranks formula (n, means,
    standard deviations) is invariant under permutation, so rho is a strictly monotone linear
    function of S. It therefore suffices to obtain the exact distribution of S, which we build
    by DP over the y-ranks while tracking how many of each tied x-rank value remain.

    This is exact -- not sampled. There is deliberately no Monte Carlo fallback: a sampled
    p-value would change between runs of the same script, and the paper reports an exact
    test. Verified against brute-force enumeration on small cases (see --selftest).
    """
    n = len(ys)
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in rx))
    sy = math.sqrt(sum((v - my) ** 2 for v in ry))
    if sx == 0 or sy == 0:
        return float("nan"), 0

    # rho = (S - n*mx*my) / (sx*sy)  =>  |rho| >= |rho_obs|  <=>  |S - c| >= |S_obs - c|
    centre = n * mx * my
    threshold = abs(rho) * sx * sy - 1e-9  # tolerance guards float noise at equality

    # Multiplicity of each distinct x-rank value; permuting equal values gives nothing new.
    counts: dict[float, int] = {}
    for v in rx:
        counts[v] = counts.get(v, 0) + 1
    values = sorted(counts)

    # dist[(remaining counts)] -> {partial S: number of distinct arrangements}
    dist: dict[tuple[int, ...], dict[float, int]] = {
        tuple(counts[v] for v in values): {0.0: 1}
    }
    for position in range(n):
        y = ry[position]
        nxt: dict[tuple[int, ...], dict[float, int]] = {}
        for remaining, sums in dist.items():
            for slot, value in enumerate(values):
                if not remaining[slot]:
                    continue
                key = list(remaining)
                key[slot] -= 1
                bucket = nxt.setdefault(tuple(key), {})
                delta = value * y
                for partial, ways in sums.items():
                    total = partial + delta
                    bucket[total] = bucket.get(total, 0) + ways
        dist = nxt

    final = dist[tuple(0 for _ in values)]
    arrangements = sum(final.values())
    hits = sum(ways for s, ways in final.items() if abs(s - centre) >= threshold)
    return hits / arrangements, arrangements


def _brute_force_p(xs: list[float], ys: list[float], rho: float) -> float:
    """Reference implementation used only by --selftest."""
    perms = itertools.permutations(range(len(ys)))
    hits = 0
    total = 0
    for p in perms:
        total += 1
        if abs(spearman(xs, [ys[i] for i in p])) >= abs(rho) - 1e-12:
            hits += 1
    return hits / total


def selftest() -> int:
    """The DP is the only non-obvious piece of arithmetic here. Check it against brute-force
    enumeration on cases small enough to enumerate, including an 8-dataset subset of the
    real coding."""
    subset8 = [
        "ProtonPumpInhibitors", "OralHypoglycemics", "Statins", "CalciumChannelBlockers",
        "UrinaryIncontinence", "SkeletalMuscleRelaxants", "Triptans", "Antihistamines",
    ]
    filename, llm_cols, enc_cols = MATRIX, LLM_COLS, ENC_COLS
    matrix = load_matrix(REPO_ROOT / "analysis" / "tables" / filename)

    cases: list[tuple[str, list[float], list[float]]] = [
        (
            "8-dataset subset of the coding",
            [sum(OMIT[d]) for d in subset8],
            [(best(matrix[d], llm_cols) - best(matrix[d], enc_cols)) * 100 for d in subset8],
        ),
        # heavy ties in both variables -- the case the DP's tie handling has to get right
        ("all-tied severity", [1.0, 1.0, 0.5, 0.5, 2.0, 2.0, 0.0], [3.0, -1.0, 8.0, 2.0, -5.0, 0.5, 7.0]),
        ("no ties", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], [1.0, -2.0, 4.0, 0.0, -7.0, 9.0, 3.0]),
        ("perfectly monotone", [0.0, 1.0, 2.0], [1.0, 2.0, 3.0]),
    ]

    ok = True
    for label, xs, ys in cases:
        rho = spearman(xs, ys)
        dp, arrangements = exact_permutation_p(xs, ys, rho)
        brute = _brute_force_p(xs, ys, rho)
        agree = abs(dp - brute) < 1e-12
        ok &= agree
        print(
            f"{'PASS' if agree else 'FAIL'}  {label:<30} n={len(xs):<3} rho={rho:+.4f}  "
            f"DP p={dp:.6f} ({arrangements:,} arrangements)  brute p={brute:.6f}"
        )
    print()
    print("DP permutation p-value matches full enumeration." if ok else "MISMATCH -- do not report.")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="check the DP permutation p-value against brute-force enumeration and exit",
    )
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    filename, llm_cols, enc_cols = MATRIX, LLM_COLS, ENC_COLS
    matrix = load_matrix(REPO_ROOT / "analysis" / "tables" / filename)

    missing = sorted(set(OMIT) - set(matrix))
    if missing:
        raise SystemExit(f"datasets absent from {filename}: {missing}")

    print(f"margin basis: {filename} (encoders = {', '.join(enc_cols)})")
    print(f"{'dataset':<26} {'dur':>4} {'des':>4} {'severity':>9} {'margin(pp)':>11}")
    print("-" * 58)

    severities: list[float] = []
    margins: list[float] = []
    for dataset, (duration, design) in OMIT.items():
        severity = duration + design
        row = matrix[dataset]
        margin = (best(row, llm_cols) - best(row, enc_cols)) * 100
        severities.append(severity)
        margins.append(margin)
        print(f"{dataset:<26} {duration:>4.1f} {design:>4.1f} {severity:>9.1f} {margin:>+10.1f}")

    rho = spearman(severities, margins)
    p_value, n_perms = exact_permutation_p(severities, margins, rho)
    n = len(severities)

    print()
    print(f"n = {n}   Spearman rho (omitted-filter severity vs LLM-encoder margin) = {rho:+.3f}")
    print(f"exact permutation p (two-sided, {n_perms:,} distinct rank arrangements) = {p_value:.4f}")

    # Leave-one-out: with heavy ties and n=15, one dataset should not be carrying the result.
    los = []
    for i, dataset in enumerate(OMIT):
        xs = severities[:i] + severities[i + 1:]
        ys = margins[:i] + margins[i + 1:]
        los.append((spearman(xs, ys), dataset))
    los.sort()
    strongest, weakest = los[0], los[-1]
    print(
        f"leave-one-out rho range: {strongest[0]:+.3f} (drop {strongest[1]}) "
        f"to {weakest[0]:+.3f} (drop {weakest[1]}); sign stable: "
        f"{'yes' if all((r < 0) == (rho < 0) for r, _ in los) else 'NO'}"
    )
    print()
    print("Reported in the paper as rho = -0.419, p = 0.121, n = 15.")
    print("Direction is suggestive only: unblinded author coding, no second rater, and several")
    print("datasets run counter to the pattern. Not a powered test of the divergence effect.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
