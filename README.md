# Companion repository — Zero-Shot and Few-Shot Foundation Models for Citation Screening

Companion repository of Tsakpinis & Wolff, *Zero-Shot and Few-Shot Foundation Models for Citation
Screening in Systematic Literature Reviews* (preprint, 2026), Media Informatics Group, Faculty of
Informatics and Data Science, University of Regensburg. It contains the code, model and dataset
configuration, the 20 inclusion/exclusion criteria files, the verbatim prompts, the 10×2 fold
assignments, per-record scores for every reported configuration, and the derived tables.

## Contents
| Path | What |
|---|---|
| `src/citation_screening/` | Pipeline: data loading, prompts, inference (Bedrock), label-token scoring, metrics |
| `scripts/` | Experiment drivers and the analysis scripts behind the reported tables |
| `config/` | `models.yaml` (model IDs, prices, logprob support), `datasets.yaml` (20 datasets) |
| `criteria/` | Inclusion/exclusion criteria embedded in every prompt (one YAML per dataset) |
| `prompts/prompts_rendered.md` | All prompts verbatim (zero-shot, few-shot, chain-of-thought incl. second stage) |
| `data/folds.csv.gz` | Fold assignments (10 seeds × 2 folds), identical to the encoder baselines |
| `data/scores/*.csv.gz` | Per-record label, decision and relevance score for each model × strategy |
| `analysis/tables/` | Derived CSVs behind the tables and figures of the paper (see below) |
| `analysis/figures/` | Cost-effectiveness figure |
| `docs/data_dictionary.md` | Column definitions of the fold and score files |
| `literature_search/search_log.md` | Query strings of the related-work search |

Selected tables in `analysis/tables/`:
- `matrix_llm12_{wss,awss,nwss}.csv`: per-dataset results of all 12 LLM configurations
  (4 models × zero-shot, chain-of-thought, few-shot), including the CoT and FS-3 results that the
  paper's appendix tables do not show.
- `matrix_core6_*.csv`, `matrix_full14_wss.csv`: per-dataset results of the paper's appendix tables.
- `token_counts.csv`: number of model calls and mean input/output tokens per configuration.

Exact package versions of the analysis environment: `requirements-lock.txt` (Python 3.12).

## Reproduce the reported numbers from the shipped scores (no API access needed)
```bash
pip install numpy scikit-learn
python scripts/reproduce_from_scores.py      # recomputes every per-dataset WSS/AWSS/nWSS from
                                             # data/scores/ and checks it against analysis/tables/
                                             # (exit 0 = all match)
python scripts/criteria_divergence_correlation.py   # criteria-divergence coding and the reported
                                                    # Spearman correlation (standard library only)
```

## Re-running inference (requires AWS Bedrock access; costs money)
`scripts/run_experiment.py` (Claude Sonnet 4.6; `--strategy`, `--max-tokens 1024` for
chain-of-thought; few-shot uses k = 3 by default), `scripts/run_logprob_models.py` (GLM-5, Kimi K2.5,
Mistral Large 3; arguments `[model] [strategy] [datasets] [feature]`),
`scripts/run_cot1024.sh <model> <tier> <cost cap> [datasets]` (chain-of-thought for the logprob
models, both stages) and `scripts/score_cot_results.py` (second stage). Datasets are loaded from the
Hugging Face Hub (see `src/citation_screening/data.py`). Hosted models change over time; bit-identical
outputs cannot be guaranteed (see the paper's appendix on reproducibility). `scripts/statistical_analysis.py`
and the `scripts/derive_*.py` scripts compute the tables from the raw result files written by these
drivers, together with the published encoder and earlier-study values (`results/baselines.json`,
not included; the same values are in `analysis/tables/matrix_core6_*.csv` and `matrix_full14_wss.csv`).

## Scoring summary
Label-token models (GLM-5, Kimi K2.5, Mistral Large 3): score = summed probability of inclusion-label
variants / (inclusion + exclusion variants) among the top-20 first-token candidates; one-sided rule if
only one label appears; no score if neither (see `inference._extract_relevance_tokenizer_aware`), in
which case the metrics use a neutral 0.5 (`metrics.compute_all_metrics`).
Claude Sonnet 4.6: self-reported 0–100 score mapped to [0, 1].

## Raw API logs
The complete per-call logs (prompts, responses, log-probabilities, token counts) are not included
because of their size and are available from the authors on request. The per-record scores in
`data/scores/` reproduce every reported per-dataset metric.

## Licence
Code: MIT (`LICENSE`). Data, prompts, criteria, configuration, search log, documentation: CC BY 4.0
(`LICENSE-data`).
The benchmark datasets themselves remain under the terms of their original publishers.
