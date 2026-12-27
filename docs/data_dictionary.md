# Data dictionary

## data/folds.csv.gz
One row per (record, seed): the fold whose **test** half contains the record.
| column | meaning |
|---|---|
| dataset | benchmark dataset key (see `config/datasets.yaml`; PFOA/PFOS is written `PFOA/PFOS`) |
| record_idx | 0-based index of the record in the abstract-available subset (abstract ≥ 3 tokens), dataset order |
| record_id | PMID where the benchmark provides one, otherwise the benchmark's own `recordId` |
| label | 1 = included (Cohen: final full-text decision; SWIFT: the single distributed label), 0 = excluded |
| seed, test_fold | seed 0–9 and fold 0/1 of the 10×2 stratified cross-validation (encoder-study folds) |

## data/scores/<model>__<strategy>__<feature>.csv.gz
| column | meaning |
|---|---|
| dataset, record_idx, record_id, label | as above (feature `title`: index into the title-available subset) |
| seed, fold_idx | few-shot only: the fold in which the record was scored (scored once per seed) |
| predicted | the model's binary decision (1 = INCLUDE, 0 = EXCLUDE; an unparseable decision is recorded as 1) |
| score | relevance score in [0, 1] used for threshold metrics (empty = none; metrics then use 0.5) |
| score_method | `normalized_ta` (two-label), `include_only_ta` / `exclude_only_ta` (one-sided), `self_reported` (Sonnet); empty if no score was extracted |

Zero-shot and chain-of-thought records are scored once and sliced into the 20 folds post hoc; few-shot
records are scored once per seed with that fold's three in-context examples.
