#!/usr/bin/env python3
"""Per-dataset best LLM vs best encoder (source for the per-dataset best-LLM vs best-encoder table).

For each of the 20 datasets: the highest WSS@95% over the 12 LLM configurations
(4 models x {ZS, CoT, FS-3}, abstract input) and over the two abstract encoders
(SciBERT-A, BGE-large-A), and the signed difference (best LLM - best encoder, pp).
Values come from statistical_analysis.build_matrix, i.e. the same per-dataset
means as every other table. Writes analysis/tables/heatmap_best.csv.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import statistical_analysis as sa  # noqa: E402

OUT = ROOT / "analysis" / "tables" / "heatmap_best.csv"
STRAT_LABEL = {"zero_shot": "ZS", "cot": "CoT", "few_shot_k3": "FS-3"}
SHORT = {"claude_sonnet_46": "Sonnet", "glm_5": "GLM-5", "kimi_k25": "Kimi",
         "mistral_large_3": "Mistral"}
ENCODERS = {"SciBERT-A": "SciBERT-A", "BGE-large-A": "BGE-A"}


def main() -> None:
    llm = {f"{SHORT[m]} {STRAT_LABEL[s]}": {"type": "llm", "model": m, "strategy": s}
           for m in sa.LLM_MODELS for s in STRAT_LABEL}
    enc = {short: {"type": "baseline", "column": col} for col, short in ENCODERS.items()}
    m_llm = sa.build_matrix(llm, sa.DATASET_ORDER, "wss") * 100
    m_enc = sa.build_matrix(enc, sa.DATASET_ORDER, "wss") * 100
    if m_llm.isna().any().any() or m_enc.isna().any().any():
        sys.exit("missing values in the LLM or encoder matrix")
    rows = []
    for ds in sa.DATASET_ORDER:
        bl, be = m_llm.loc[ds].idxmax(), m_enc.loc[ds].idxmax()
        lv, ev = m_llm.loc[ds, bl], m_enc.loc[ds, be]
        ties = [c for c in m_llm.columns if c != bl and round(m_llm.loc[ds, c], 1) == round(lv, 1)]
        rows.append({"dataset": ds, "best_llm": bl, "best_llm_wss": round(lv, 1),
                     "best_llm_ties": ";".join(ties), "best_encoder": be,
                     "best_encoder_wss": round(ev, 1), "delta_pp": round(lv - ev, 1),
                     "winner": "LLM" if lv > ev else "Encoder"})
    df = pd.DataFrame(rows).sort_values("delta_pp", ascending=False)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
