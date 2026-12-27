#!/usr/bin/env python3
"""Mean token counts per configuration (model x strategy x input feature).

Summed over the 20 datasets from each result file's cost_summary: number of model calls,
total input and output tokens, and the mean per call. Few-shot scores every record once
per seed (10 calls per record in the 10x2 cross-validation). For the chain-of-thought
runs of the three label-token models the counts cover the first (reasoning) stage; the
second, single-token scoring pass is recorded only as a cost (scoring_pass_cost_usd).

Writes analysis/tables/token_counts.csv.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import statistical_analysis as sa  # noqa: E402

CONFIGS = [(m, s, "abstract") for m in sa.LLM_MODELS for s in sa.STRATEGIES] + [
    ("kimi_k25", "zero_shot", "title"),
]


def main() -> None:
    rows = []
    for model, strategy, feature in CONFIGS:
        calls = tok_in = tok_out = 0
        for ds in sa.DATASET_ORDER:
            path = sa._result_path(ds, model, strategy, feature)
            if not path.exists():
                sys.exit(f"missing result file: {path.name}")
            cs = sa._extract_summary_fields(path)["cost_summary"]
            calls += cs["total_calls"]
            tok_in += cs["total_tokens_in"]
            tok_out += cs["total_tokens_out"]
        two_stage = strategy == "cot" and model in sa.SCORED_MODELS
        rows.append({
            "model": sa.LLM_MODELS[model],
            "strategy": sa.STRATEGIES[strategy],
            "feature": feature,
            "calls": calls,
            "total_tokens_in": tok_in,
            "total_tokens_out": tok_out,
            "mean_tokens_in_per_call": round(tok_in / calls, 1),
            "mean_tokens_out_per_call": round(tok_out / calls, 1),
            "counts_cover": "stage 1 (reasoning) only" if two_stage else "all calls",
        })
    out = sa.TABLES_DIR / "token_counts.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
