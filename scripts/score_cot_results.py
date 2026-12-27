#!/usr/bin/env python3
"""Score existing CoT results with a second-pass logprobs call.

CoT responses start with reasoning text, so the first token is never
INCLUDE/EXCLUDE — logprobs-based scoring fails. This script makes a
lightweight follow-up call per paper: sends the original prompt + CoT
reasoning + a scoring instruction, and extracts P(INCLUDE) from the
first token's logprobs.

Usage:
    python scripts/score_cot_results.py --model glm_5
    python scripts/score_cot_results.py --model glm_5 --dataset Antihistamines
    python scripts/score_cot_results.py --model all
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from citation_screening.inference import (
    BedrockProvider,
    CostTracker,
    CredentialError,
    SCORING_MODE,
    SERVICE_TIER,
    TOP_LOGPROBS,
    _score_logprobs,
    load_model_config,
)
from citation_screening.metrics import aggregate_fold_metrics, compute_all_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(
    os.environ.get("SCREENING_RESULTS_DIR", str(Path(__file__).parent.parent / "results"))
)
CONCURRENCY = int(os.environ.get("SCREENING_CONCURRENCY", "8"))
STAGE2_MAX_ATTEMPTS = int(os.environ.get("FOLD_MAX_ATTEMPTS", "6"))
STAGE2_RETRY_WAIT_S = int(os.environ.get("FOLD_RETRY_WAIT_S", "300"))

SCORING_SYSTEM_PROMPT = (
    "You previously analyzed a publication for a systematic review. "
    "Based on your analysis below, state your final screening decision "
    "as a single word: INCLUDE or EXCLUDE"
)

MODELS_NEEDING_SCORING = ["glm_5", "kimi_k25", "mistral_large_3"]

ALL_DATASETS = [
    "ACEInhibitors", "ADHD", "Antihistamines", "AtypicalAntipsychotics", "BPA",
    "BetaBlockers", "CalciumChannelBlockers", "Estrogens", "Fluoride", "NSAIDs",
    "Neuropain", "Opiods", "OralHypoglycemics", "PFOA_PFOS", "ProtonPumpInhibitors",
    "SkeletalMuscleRelaxants", "Statins", "Transgenerational", "Triptans",
    "UrinaryIncontinence",
]


def _create_fold_indices(labels: list[int], n_iterations: int = 10, k: int = 2):
    """Recreate the exact fold indices used in the experiment."""
    fold_defs = []
    for seed in range(n_iterations):
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for fold_idx, (train_idxs, test_idxs) in enumerate(
            skf.split(np.zeros(len(labels)), labels)
        ):
            fold_defs.append((seed, fold_idx, train_idxs.tolist(), test_idxs.tolist()))
    return fold_defs


def _score_single_paper(args: tuple) -> dict:
    """Make a scoring call for a single paper."""
    idx, user_msg, provider, model_id, model_config = args[:5]

    start = time.perf_counter()
    try:
        body = {
            "messages": [
                {"role": "system", "content": SCORING_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": 5,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
        }

        response = provider.client.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
            serviceTier=SERVICE_TIER,
        )
        served_tier = response.get("ResponseMetadata", {}).get("HTTPHeaders", {}).get(
            "x-amzn-bedrock-service-tier")

        elapsed_ms = (time.perf_counter() - start) * 1000
        result = json.loads(response["body"].read())

        choices = result.get("choices", [{}])
        choice = choices[0] if choices else {}
        usage = result.get("usage", {})
        tokens_in = usage.get("prompt_tokens", 0)
        tokens_out = usage.get("completion_tokens", 0)

        price_in = model_config.get("price_per_m_input", 0) / 1_000_000
        price_out = model_config.get("price_per_m_output", 0) / 1_000_000
        cost = tokens_in * price_in + tokens_out * price_out

        logprobs_data = choice.get("logprobs", {})
        logprobs_content = logprobs_data.get("content", []) if logprobs_data else []

        relevance_score, logprobs_debug = _score_logprobs(logprobs_content)
        method_name = "logprobs_scoring_pass"
        if isinstance(logprobs_debug, dict):
            logprobs_debug["service_tier"] = served_tier

        return {
            "idx": idx,
            "relevance_score": relevance_score,
            "score_method": method_name if relevance_score is not None else None,
            "logprobs_raw": logprobs_debug,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": elapsed_ms,
            "cost_usd": cost,
            "error": None,
        }

    except Exception as e:
        elapsed_ms = (time.perf_counter() - start) * 1000
        error_str = str(e)
        if any(p.lower() in error_str.lower() for p in [
            "InvalidSignatureException", "ExpiredTokenException",
            "Signature expired", "credentials", "UnrecognizedClientException",
        ]):
            raise CredentialError(error_str) from e

        return {
            "idx": idx,
            "relevance_score": None,
            "score_method": None,
            "logprobs_raw": None,
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_ms": elapsed_ms,
            "cost_usd": 0.0,
            "error": error_str,
        }


def score_cot_file(result_path: Path, model_key: str, dry_run: bool = False) -> dict:
    """Score all papers in a CoT result file with a second-pass logprobs call."""
    logger.info(f"Loading {result_path.name}")
    data = json.loads(result_path.read_text())

    full_pass = data.get("full_pass", {})
    raw_responses = full_pass.get("raw_responses", [])

    if not raw_responses:
        logger.warning(f"  No raw_responses in {result_path.name}, skipping")
        return {"skipped": True}

    SCORED_METHODS = {"logprobs_scoring_pass"}
    already_scored = sum(
        1 for r in raw_responses
        if r.get("score_method") in SCORED_METHODS
    )
    if already_scored == len(raw_responses):
        logger.info(f"  Already scored ({already_scored}/{len(raw_responses)}), skipping")
        return {"skipped": True, "already_done": True}

    if already_scored > 0:
        logger.info(f"  Partially scored ({already_scored}/{len(raw_responses)}), resuming")

    if dry_run:
        logger.info(f"  DRY RUN: would score {len(raw_responses) - already_scored} papers")
        return {"dry_run": True, "papers": len(raw_responses) - already_scored}

    model_config = load_model_config(model_key)
    model_id = model_config["model_id"]
    provider = BedrockProvider(region=model_config.get("region", "us-east-1"))
    cost_tracker = CostTracker()

    scored_count = 0
    errors = 0
    for attempt in range(1, STAGE2_MAX_ATTEMPTS + 1):
        # Attempt 1: every record not yet scored. Later attempts: only records whose
        # stage-2 call failed (a record with no label variant is a valid outcome).
        work_items = []
        for idx, resp in enumerate(raw_responses):
            if resp.get("score_method") in SCORED_METHODS:
                continue
            if attempt > 1 and not resp.get("scoring_pass_error"):
                continue
            cot_reasoning = resp.get("raw_response", "")
            original_prompt = resp.get("user_prompt", "")
            user_msg = (
                f"Original screening request:\n{original_prompt}\n\n"
                f"Your analysis:\n{cot_reasoning}\n\n"
                f"Final decision (single word):"
            )
            work_items.append((idx, user_msg, provider, model_id, model_config))

        logger.info(f"  Scoring {len(work_items)} papers with {CONCURRENCY} workers (attempt {attempt})")
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
            futures = {executor.submit(_score_single_paper, item): item[0] for item in work_items}
            pbar = tqdm(total=len(work_items), desc="  Scoring", leave=False)
            for future in as_completed(futures):
                try:
                    result = future.result()
                except CredentialError:
                    logger.error("Credential error — stopping. Refresh credentials and rerun.")
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
                idx = result["idx"]
                raw_responses[idx]["relevance_score"] = result["relevance_score"]
                raw_responses[idx]["score_method"] = result["score_method"]
                raw_responses[idx]["scoring_pass_logprobs"] = result["logprobs_raw"]
                raw_responses[idx]["scoring_pass_cost_usd"] = result["cost_usd"]
                raw_responses[idx]["scoring_pass_tokens_in"] = result["tokens_in"]
                raw_responses[idx]["scoring_pass_tokens_out"] = result["tokens_out"]
                raw_responses[idx]["scoring_pass_error"] = result["error"]
                cost_tracker.record_from_dict(result)
                scored_count += 1
                pbar.update(1)
            pbar.close()
        errors = sum(1 for r in raw_responses if r.get("scoring_pass_error"))
        if errors == 0:
            break
        logger.warning(f"  {errors} failed stage-2 calls — not aggregated; retry in {STAGE2_RETRY_WAIT_S}s")
        if attempt == STAGE2_MAX_ATTEMPTS:
            raise RuntimeError(f"{result_path.name}: {errors} failed stage-2 calls after "
                               f"{STAGE2_MAX_ATTEMPTS} attempts; file not updated")
        time.sleep(STAGE2_RETRY_WAIT_S)

    logger.info(
        f"  Scored {scored_count} papers, {errors} errors, "
        f"cost=${cost_tracker.total_cost_usd:.4f}"
    )

    n_with_score = sum(1 for r in raw_responses if r.get("relevance_score") is not None)
    logger.info(f"  Score coverage: {n_with_score}/{len(raw_responses)}")

    all_labels = [r["true_label"] for r in raw_responses]
    all_predictions = [r["predicted"] for r in raw_responses]
    all_scores = [r.get("relevance_score") for r in raw_responses]

    fold_defs = _create_fold_indices(all_labels, n_iterations=10)

    data["fold_results"] = []
    for seed, fold_idx, _, test_idxs in fold_defs:
        fold_labels = [all_labels[i] for i in test_idxs]
        fold_preds = [all_predictions[i] for i in test_idxs]
        fold_scores = [all_scores[i] for i in test_idxs]

        fold_metrics = compute_all_metrics(fold_labels, fold_preds, scores=fold_scores)

        data["fold_results"].append({
            "seed": seed,
            "fold_idx": fold_idx,
            "n_test": len(test_idxs),
            "metrics": fold_metrics,
            "cost": {"total_cost_usd": 0, "total_tokens_in": 0,
                     "total_tokens_out": 0, "total_calls": 0,
                     "avg_latency_ms": 0, "errors": 0},
        })

    fold_metrics_list = [fr["metrics"] for fr in data["fold_results"]]
    data["aggregate_metrics"] = aggregate_fold_metrics(fold_metrics_list)

    # Stage-2 cost over ALL records (not only this run's), so a resumed scoring pass is
    # not under-counted; stage-1 cost is kept separately in cost_summary.stage1_cost_usd.
    existing_cost = data.get("cost_summary", {})
    stage1 = existing_cost.get("stage1_cost_usd", existing_cost.get("total_cost_usd", 0))
    scoring_cost = {
        "total_cost_usd": round(sum(r.get("scoring_pass_cost_usd") or 0 for r in raw_responses), 6),
        "total_tokens_in": sum(r.get("scoring_pass_tokens_in") or 0 for r in raw_responses),
        "total_tokens_out": sum(r.get("scoring_pass_tokens_out") or 0 for r in raw_responses),
        "total_calls": sum(1 for r in raw_responses if r.get("scoring_pass_logprobs") is not None),
    }
    data["scoring_pass_cost"] = scoring_cost
    data["cost_summary"]["stage1_cost_usd"] = stage1
    data["cost_summary"]["scoring_pass_cost_usd"] = scoring_cost["total_cost_usd"]
    data["cost_summary"]["total_cost_usd"] = stage1 + scoring_cost["total_cost_usd"]
    data.setdefault("metadata", {})["stage2"] = {
        "scoring_mode": SCORING_MODE, "top_logprobs": TOP_LOGPROBS,
        "service_tier": SERVICE_TIER, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    result_path.write_text(json.dumps(data, indent=2, default=str))

    agg = data["aggregate_metrics"]
    thresh = agg.get("threshold", {})
    logger.info(
        f"  Updated: threshold WSS@95={thresh.get('avg_wss_at_95')}, "
        f"scoring cost=${scoring_cost['total_cost_usd']:.4f}"
    )

    return {
        "scored": scored_count,
        "errors": errors,
        "scoring_cost": scoring_cost["total_cost_usd"],
        "threshold_wss": thresh.get("avg_wss_at_95"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Score CoT results with second-pass logprobs calls"
    )
    parser.add_argument(
        "--model", required=True,
        help="Model key (glm_5, kimi_k25, mistral_large_3) or 'all'",
    )
    parser.add_argument(
        "--dataset", default="all",
        help="Dataset name or 'all' (default: all)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print what would be done without making API calls",
    )

    args = parser.parse_args()

    models = MODELS_NEEDING_SCORING if args.model == "all" else [args.model]
    datasets = ALL_DATASETS if args.dataset == "all" else [args.dataset]

    total_cost = 0.0
    for model_key in models:
        logger.info(f"\n{'='*60}")
        logger.info(f"Model: {model_key}")
        logger.info(f"{'='*60}")

        for dataset in datasets:
            safe_dataset = dataset.replace("/", "_")
            result_path = RESULTS_DIR / f"{safe_dataset}__{model_key}__cot__abstract.json"

            if not result_path.exists():
                logger.warning(f"  {result_path.name} not found, skipping")
                continue

            try:
                result = score_cot_file(
                    result_path, model_key,
                    dry_run=args.dry_run,
                )
                total_cost += result.get("scoring_cost", 0)
            except CredentialError:
                # Wait for refreshed credentials instead of exiting, then redo this dataset (it resumes).
                while True:
                    logger.error("Credentials expired — refresh AWS credentials; retrying in 5 min")
                    time.sleep(300)
                    try:
                        result = score_cot_file(result_path, model_key, dry_run=args.dry_run)
                        total_cost += result.get("scoring_cost", 0)
                        break
                    except CredentialError:
                        continue
            except Exception as e:
                logger.error(f"  Failed: {e}", exc_info=True)
                continue

    logger.info(f"\nTotal scoring pass cost: ${total_cost:.2f}")


if __name__ == "__main__":
    main()
