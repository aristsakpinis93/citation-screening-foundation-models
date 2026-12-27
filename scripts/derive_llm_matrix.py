#!/usr/bin/env python3
"""Per-dataset results for all 12 LLM configurations (4 models x {ZS, CoT, FS-3}).

The paper's per-dataset appendix tables show the Core-6 classifiers only; this script
writes the complete per-dataset values for every LLM configuration, abstract input, on
all three metrics. Values come from statistical_analysis.build_matrix, i.e. the same
per-dataset means (over the 20 folds) as every other table.

Writes analysis/tables/matrix_llm12_{wss,awss,nwss}.csv.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import statistical_analysis as sa  # noqa: E402


def main() -> None:
    classifiers = {
        f"{label} ({sa.STRATEGIES[strat]})": {"type": "llm", "model": model, "strategy": strat}
        for model, label in sa.LLM_MODELS.items()
        for strat in sa.STRATEGIES
    }
    for metric in ("wss", "awss", "nwss"):
        matrix = sa.build_matrix(classifiers, sa.DATASET_ORDER, metric)
        if matrix.isna().any().any():
            sys.exit(f"missing values in the {metric} matrix")
        out = sa.TABLES_DIR / f"matrix_llm12_{metric}.csv"
        matrix.to_csv(out)
        print(f"wrote {out.relative_to(ROOT)}  ({matrix.shape[0]} datasets x {matrix.shape[1]} configurations)")


if __name__ == "__main__":
    main()
