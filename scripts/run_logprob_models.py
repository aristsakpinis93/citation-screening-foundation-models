#!/usr/bin/env python3
"""Driver for the label-token (logprob) models.

Runs inference for the three logprob-scored models (GLM-5, Kimi K2.5,
Mistral Large 3) on all 20 datasets with the label-token scorer
(top_logprobs=20), writing to results_logprob/ (the directory the analysis
reads these models from). Claude Sonnet 4.6 (self-reported score)
uses scripts/run_experiment.py. Idempotent: datasets whose output file
already has aggregate_metrics are skipped, so the run resumes cleanly.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Must be set before importing the package (read at module import time).
os.environ.setdefault("TOP_LOGPROBS", "20")
os.environ.setdefault("SCREENING_RESULTS_DIR", "results_logprob")
os.environ.setdefault("SCREENING_CONCURRENCY", "48")
os.environ.setdefault("SERVICE_TIER", "default")  # "flex" = discounted tier

from citation_screening.data import ALL_DATASETS  # noqa: E402
from citation_screening.experiment import RESULTS_DIR, run_experiment  # noqa: E402
from citation_screening.inference import CredentialError  # noqa: E402

MODELS = ["glm_5", "kimi_k25", "mistral_large_3"]
# Strategy is selectable (argv[2] or STRATEGY env); default zero_shot.
STRATEGY = os.environ.get("STRATEGY", "zero_shot")
# k=3 examples for few-shot, as reported in the paper.
K_SHOT = 3
# Spend guard per model process, at Standard list price; abort before starting a dataset once exceeded.
MAX_COST_PER_MODEL = float(os.environ.get("MAX_COST_PER_MODEL", "1500"))
FEATURE_ARG = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("FEATURE", "abstract")


def _done(model: str, dataset: str, strategy: str) -> tuple[bool, float]:
    """(complete?, recorded cost) for an existing output file."""
    safe = dataset.replace("/", "_")
    suffix = f"_k{K_SHOT}" if strategy in ("few_shot", "cot_few_shot") else ""
    fp = RESULTS_DIR / f"{safe}__{model}__{strategy}{suffix}__{FEATURE_ARG}.json"
    if not fp.exists():
        return False, 0.0
    try:
        d = json.load(open(fp))
        return bool(d.get("aggregate_metrics")), (d.get("cost_summary") or {}).get("total_cost_usd", 0.0)
    except Exception:
        return False, 0.0


def main():
    # Optional single-model filter (argv[1]) so the three models can be run as
    # separate parallel processes — they hit distinct Bedrock model endpoints
    # with independent throttle quotas. Optional strategy (argv[2]).
    models = MODELS
    if len(sys.argv) > 1 and sys.argv[1] in MODELS:
        models = [sys.argv[1]]
    strategy = sys.argv[2] if len(sys.argv) > 2 else STRATEGY
    # Optional dataset filter (argv[3], comma-separated) for smoke tests.
    datasets = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] != "all" else ALL_DATASETS
    # Optional input feature (argv[4], default abstract), e.g. "title" for the
    # Kimi title-only experiment.
    feature = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("FEATURE", "abstract")
    print(f"Output dir: {RESULTS_DIR}  | models={models} | strategy={strategy} | "
          f"top_logprobs={os.environ['TOP_LOGPROBS']} "
          f"conc={os.environ['SCREENING_CONCURRENCY']} tier={os.environ['SERVICE_TIER']} "
          f"k_shot={K_SHOT} feature={feature} max_tokens={os.environ.get('MAX_TOKENS', '256')} "
          f"cap/model=${MAX_COST_PER_MODEL:.0f}", flush=True)
    for model in models:
        spent = 0.0
        for ds in datasets:
            done, cost_done = _done(model, ds, strategy)
            if done:
                spent += cost_done
                print(f"SKIP  {model:16} {ds} (already complete, ${cost_done:.2f})", flush=True)
                continue
            if spent > MAX_COST_PER_MODEL:
                print(f"STOP  {model:16} spend guard: ${spent:.2f} > ${MAX_COST_PER_MODEL:.0f}", flush=True)
                break
            print(f"RUN   {model:16} {ds}", flush=True)
            try:
                while True:
                    try:
                        res = run_experiment(
                            dataset_name=ds, model_key=model,
                            strategy=strategy, feature=feature,
                            k_shot=K_SHOT,
                            max_tokens=int(os.environ.get("MAX_TOKENS", "256")),
                        )
                        break
                    except CredentialError as ce:
                        # Expired AWS session credentials: wait for them to be refreshed, then resume
                        # this dataset (completed folds are kept and skipped).
                        print(f"WAIT  {model:16} {ds}: credentials expired ({str(ce)[:80]}); "
                              f"refresh AWS credentials — retrying every 5 min", flush=True)
                        time.sleep(300)
                agg = res.get("aggregate_metrics", {}).get("threshold", {})
                cost = res.get("cost_summary", {}).get("total_cost_usd", 0)
                spent += cost
                print(f"DONE  {model:16} {ds}  WSS@95={agg.get('avg_wss_at_95')}  ${cost:.2f}  (model total ${spent:.2f})",
                      flush=True)
            except Exception as e:
                print(f"FAIL  {model:16} {ds}: {e}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
