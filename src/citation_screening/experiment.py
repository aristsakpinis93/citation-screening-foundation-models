"""Experiment orchestrator for citation screening with foundation models.

Runs model × dataset × strategy × feature × fold experiments with
resumption support and structured JSON output.
"""

import json
import logging
import os
import time
from pathlib import Path

from tqdm import tqdm

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .data import (
    FoldData,
    load_dataset_df,
)
from .inference import (
    SCORING_MODE, SERVICE_TIER, TOP_LOGPROBS,
    CostTracker, load_model_config, predict,
)
from .metrics import aggregate_fold_metrics, compute_all_metrics
from .prompts import build_prompt

logger = logging.getLogger(__name__)

# Output directory (overridable via the SCREENING_RESULTS_DIR environment variable).
RESULTS_DIR = Path(
    os.environ.get(
        "SCREENING_RESULTS_DIR",
        str(Path(__file__).parent.parent.parent / "results"),
    )
)


def _result_path(
    dataset_name: str,
    model_key: str,
    strategy: str,
    feature: str,
    k_shot: int = 0,
) -> Path:
    """Generate the result file path for an experiment.

    For strategies with examples (few_shot, cot_few_shot), k_shot is included
    in the filename to distinguish different k values.
    """
    safe_dataset = dataset_name.replace("/", "_")
    if k_shot > 0:
        return RESULTS_DIR / f"{safe_dataset}__{model_key}__{strategy}_k{k_shot}__{feature}.json"
    return RESULTS_DIR / f"{safe_dataset}__{model_key}__{strategy}__{feature}.json"


def _fold_result_exists(result_path: Path, seed: int, fold_idx: int) -> bool:
    """Check if a specific fold result already exists (for resumption)."""
    if not result_path.exists():
        return False
    with open(result_path) as f:
        data = json.load(f)
    for fold in data.get("fold_results", []):
        if fold["seed"] == seed and fold["fold_idx"] == fold_idx:
            return True
    return False


def _load_or_init_result(result_path: Path, metadata: dict) -> dict:
    """Load existing result file or initialize a new one."""
    if result_path.exists():
        with open(result_path) as f:
            return json.load(f)
    return {
        "metadata": metadata,
        "fold_results": [],
        "aggregate_metrics": None,
        "cost_summary": None,
    }


def _save_checkpoint(path: Path, responses: list, n_total: int) -> None:
    """Persist partial per-paper responses atomically.

    Written via a temp file + os.replace so an interrupt during the write cannot
    leave a truncated checkpoint behind. Records are stored index-keyed so a
    partially complete pass restores to the exact same positions.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_total": n_total,
        "responses": {str(i): r for i, r in enumerate(responses) if r is not None},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, default=str)
    os.replace(tmp, path)


def _load_checkpoint(path: Path, n_total: int) -> list | None:
    """Restore partial responses, or None if absent/unusable.

    A checkpoint whose n_total differs from the current work set belongs to a
    different pass (e.g. a changed dataset) and is ignored rather than trusted.
    """
    if not path.exists():
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"  Ignoring unreadable checkpoint {path.name}: {e}")
        return None
    if payload.get("n_total") != n_total:
        logger.warning(
            f"  Ignoring checkpoint {path.name}: it holds {payload.get('n_total')} "
            f"papers but this pass has {n_total}"
        )
        return None
    responses: list = [None] * n_total
    for k, v in payload.get("responses", {}).items():
        idx = int(k)
        if 0 <= idx < n_total:
            responses[idx] = v
    return responses


def _process_single_paper(args: tuple) -> dict:
    """Process a single paper — used by ThreadPoolExecutor."""
    text, true_label, model_key, prompt_kwargs, max_tokens, temperature = args

    prompt = build_prompt(text=text, **prompt_kwargs)

    result = predict(
        model_key=model_key,
        system_msg=prompt["system"],
        user_msg=prompt["user"],
        max_tokens=max_tokens,
        temperature=temperature,
    )

    pred = result.decision if result.decision is not None else 1
    return {
        "input_text": text,
        "system_prompt": prompt["system"],
        "user_prompt": prompt["user"],
        "true_label": true_label,
        "predicted": pred,
        "relevance_score": result.relevance_score,
        "score_method": result.score_method,
        "logprobs_raw": result.logprobs_raw,
        "raw_response": result.raw_response,
        "parse_failed": result.decision is None,
        "error": result.error,
        "stop_reason": result.stop_reason,
        "tokens_in": result.tokens_in,
        "tokens_out": result.tokens_out,
        "latency_ms": result.latency_ms,
        "cost_usd": result.cost_usd,
    }


# Default concurrency — can be overridden via environment variable
DEFAULT_CONCURRENCY = int(os.environ.get("SCREENING_CONCURRENCY", "8"))
FOLD_MAX_ATTEMPTS = int(os.environ.get("FOLD_MAX_ATTEMPTS", "6"))
FOLD_RETRY_WAIT_S = int(os.environ.get("FOLD_RETRY_WAIT_S", "300"))


def run_fold(
    fold: FoldData,
    model_key: str,
    strategy: str,
    k_shot: int = 10,
    max_tokens: int = 256,
    temperature: float = 0.0,
    examples_override: list[dict] | None = None,
    max_workers: int | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_every: int = 250,
) -> dict:
    """Run inference on a single fold/iteration and return results.

    Args:
        examples_override: Pre-sampled few-shot examples (from run_experiment);
            required for few-shot strategies.
        max_workers: Number of concurrent API calls. Defaults to DEFAULT_CONCURRENCY.
            Set to 1 for sequential execution.
        checkpoint_path: If set, completed per-paper responses are written here
            every `checkpoint_every` records and reloaded on restart. A long
            single-pass run (tens of thousands of papers) otherwise loses
            everything when credentials expire mid-run.
        checkpoint_every: Records between checkpoint writes.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    if max_workers is None:
        max_workers = DEFAULT_CONCURRENCY

    cost_tracker = CostTracker()

    # Check if model needs score-requesting prompts (no logprobs)
    model_config = load_model_config(model_key)
    needs_score = not model_config.get("supports_logprobs", False)

    # Few-shot examples are sampled by run_experiment (_sample_examples_from_indices)
    examples = examples_override
    if examples is None and strategy in ("few_shot", "cot_few_shot"):
        raise ValueError("few-shot examples must be passed via examples_override")

    # Build common prompt kwargs (same for all papers in this fold)
    prompt_kwargs = {
        "dataset_name": fold.dataset_name,
        "feature": fold.feature,
        "strategy": strategy,
        "examples": examples,
        "needs_score": needs_score,
    }

    # Prepare work items
    work_items = [
        (text, true_label, model_key, prompt_kwargs, max_tokens, temperature)
        for text, true_label in zip(fold.test_texts, fold.test_labels)
    ]

    # Run inference — concurrent if max_workers > 1, sequential otherwise
    raw_responses: list[dict | None] = [None] * len(work_items)

    # Resume from a checkpoint if one exists for this exact work set.
    done_count = 0
    if checkpoint_path is not None:
        restored = _load_checkpoint(checkpoint_path, len(work_items))
        if restored is not None:
            raw_responses = restored
            done_count = sum(1 for r in raw_responses if r is not None)
            if done_count:
                logger.info(
                    f"  Resuming from checkpoint: {done_count}/{len(work_items)} "
                    f"papers already scored"
                )

    todo = [i for i, r in enumerate(raw_responses) if r is None]
    pbar = tqdm(total=len(work_items), desc=f"  Fold {fold.seed}/{fold.fold_idx}", leave=False)
    pbar.update(done_count)
    since_checkpoint = 0

    def _checkpoint() -> None:
        if checkpoint_path is not None:
            _save_checkpoint(checkpoint_path, raw_responses, len(work_items))

    try:
        if max_workers <= 1:
            # Sequential
            for i in todo:
                raw_responses[i] = _process_single_paper(work_items[i])
                pbar.update(1)
                since_checkpoint += 1
                if since_checkpoint >= checkpoint_every:
                    _checkpoint()
                    since_checkpoint = 0
        else:
            # Concurrent, with a BOUNDED in-flight window. Submitting all N items
            # up front means an abort has to drain every already-queued future
            # (tens of thousands of doomed calls against dead credentials), so we
            # keep only ~2x max_workers pending and top up as they complete.
            pending: dict = {}
            it = iter(todo)
            executor = ThreadPoolExecutor(max_workers=max_workers)
            window = max_workers * 2
            try:
                def _submit_next() -> bool:
                    try:
                        i = next(it)
                    except StopIteration:
                        return False
                    pending[executor.submit(_process_single_paper, work_items[i])] = i
                    return True

                while len(pending) < window and _submit_next():
                    pass

                while pending:
                    done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                    for future in done:
                        idx = pending.pop(future)
                        # CredentialError propagates out of future.result() here:
                        # we checkpoint and abort rather than burn the remaining
                        # queue on credentials that cannot succeed.
                        raw_responses[idx] = future.result()
                        pbar.update(1)
                        since_checkpoint += 1
                        if since_checkpoint >= checkpoint_every:
                            _checkpoint()
                            since_checkpoint = 0
                    while len(pending) < window and _submit_next():
                        pass
            except BaseException:
                for f in pending:
                    f.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                executor.shutdown(wait=True)
    except BaseException:
        # Persist whatever completed before re-raising (credential expiry,
        # Ctrl-C, or any hard failure) so a restart resumes instead of redoing.
        _checkpoint()
        pbar.close()
        raise

    _checkpoint()
    pbar.close()

    missing = [i for i, r in enumerate(raw_responses) if r is None]
    if missing:
        raise RuntimeError(
            f"{len(missing)} papers produced no response for fold "
            f"{fold.seed}/{fold.fold_idx} — refusing to compute metrics on a partial pass"
        )

    # Every slot is filled (guarded above), so this is a list[dict].
    responses: list[dict] = [r for r in raw_responses if r is not None]

    # Aggregate results
    predictions = [r["predicted"] for r in responses]
    for r in responses:
        cost_tracker.record_from_dict(r)

    # Collect relevance scores for threshold-based metrics
    relevance_scores = [r.get("relevance_score") for r in responses]

    # Compute metrics (both binary and threshold-based)
    metrics = compute_all_metrics(fold.test_labels, predictions, scores=relevance_scores)

    return {
        "seed": fold.seed,
        "fold_idx": fold.fold_idx,
        "n_test": len(fold.test_labels),
        "n_train": len(fold.train_labels),
        "few_shot_examples": examples,
        "metrics": metrics,
        "cost": cost_tracker.summary(),
        "n_parse_failures": sum(1 for r in responses if r["parse_failed"]),
        "raw_responses": responses,
    }


def _create_fold_indices(labels: list[int], n_iterations: int = 10, k: int = 2):
    """Recreate the exact 10×2 fold indices from the encoder paper.

    Uses StratifiedKFold with seeds 0-9, n_splits=2.
    Returns list of (seed, fold_idx, train_indices, test_indices).
    """
    folds = []
    for seed in range(n_iterations):
        skf = StratifiedKFold(n_splits=k, random_state=seed, shuffle=True)
        for fold_idx, (train_idxs, test_idxs) in enumerate(
            skf.split(np.zeros(len(labels)), labels)
        ):
            folds.append((seed, fold_idx, train_idxs.tolist(), test_idxs.tolist()))
    return folds


def _sample_examples_from_indices(
    texts: list[str],
    labels: list[int],
    train_idxs: list[int],
    k: int,
    seed: int,
) -> list[dict]:
    """Sample k examples from the train fold indices.

    Stratified: at least 1 positive and 1 negative, rest reflecting class imbalance.
    """
    rng = np.random.RandomState(seed)

    train_labels = [labels[i] for i in train_idxs]
    pos_train = [train_idxs[j] for j, l in enumerate(train_labels) if l == 1]
    neg_train = [train_idxs[j] for j, l in enumerate(train_labels) if l == 0]

    n_pos = max(1, round(k * len(pos_train) / len(train_idxs)))
    n_pos = min(n_pos, len(pos_train), k - 1)
    n_neg = k - n_pos
    n_neg = min(n_neg, len(neg_train))

    selected = (
        rng.choice(pos_train, size=n_pos, replace=False).tolist()
        + rng.choice(neg_train, size=n_neg, replace=False).tolist()
    )
    rng.shuffle(selected)

    return [{"text": texts[i], "label": labels[i]} for i in selected]


def run_experiment(
    dataset_name: str,
    model_key: str,
    strategy: str = "zero_shot",
    feature: str = "abstract",
    k_shot: int = 10,
    n_iterations: int = 10,
    max_tokens: int = 256,
    temperature: float = 0.0,
    resume: bool = True,
) -> dict:
    """Run a complete experiment: dataset × model × strategy × feature.

    Evaluation design:
    - ZS/CoT: Single pass on full dataset. Results sliced post-hoc into 10×2
      folds (same fold indices as encoder paper) for paired comparison.
    - FS/CoT-FS: 10×2 fold CV. k_shot examples drawn from the train fold (k=3 in
      the paper; the drivers pass it explicitly), tested on the test fold. Paired
      per fold with the encoder paper.

    Both yield 20 fold-level metrics averaged for the final result.
    """
    has_examples = strategy in ("few_shot", "cot_few_shot")

    result_path = _result_path(dataset_name, model_key, strategy, feature, k_shot=k_shot if has_examples else 0)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "dataset_name": dataset_name,
        "model_key": model_key,
        "strategy": strategy,
        "feature": feature,
        "k_shot": k_shot if has_examples else 0,
        "n_iterations": n_iterations,
        "eval_design": "fold_cv" if has_examples else "single_pass_posthoc_fold",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "scoring_mode": SCORING_MODE,
        "top_logprobs": TOP_LOGPROBS,
        "service_tier": SERVICE_TIER,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    experiment_data = _load_or_init_result(result_path, metadata)

    # Load dataset and prepare
    logger.info(f"Loading dataset: {dataset_name}")
    df = load_dataset_df(dataset_name)
    df = df[df[feature].str.split().str.len() >= 3].reset_index(drop=True)

    all_texts = df[feature].tolist()
    all_labels = df["labels"].tolist()

    # Create 10×2 fold indices (same as encoder paper)
    fold_defs = _create_fold_indices(all_labels, n_iterations=n_iterations)

    if has_examples:
        # FS/CoT-FS: run each fold separately (examples from train fold)
        logger.info(
            f"Running {dataset_name} | {model_key} | {strategy} | {feature} | "
            f"10×2 fold CV | k={k_shot} | {len(all_texts)} papers"
        )

        for seed, fold_idx, train_idxs, test_idxs in tqdm(
            fold_defs, desc=f"{dataset_name}/{model_key}"
        ):
            if resume and _fold_result_exists(result_path, seed, fold_idx):
                logger.info(f"  Skipping fold {seed}/{fold_idx} (already done)")
                continue

            examples = _sample_examples_from_indices(
                all_texts, all_labels, train_idxs, k=k_shot, seed=seed * 10 + fold_idx
            )
            test_texts = [all_texts[i] for i in test_idxs]
            test_labels = [all_labels[i] for i in test_idxs]

            fold = FoldData(
                train_texts=[], train_labels=[],
                test_texts=test_texts, test_labels=test_labels,
                dataset_name=dataset_name, feature=feature,
                seed=seed, fold_idx=fold_idx,
            )

            # Never persist a fold containing failed calls (e.g. Flex capacity
            # ServiceUnavailable, timeouts, no network): they would be saved as
            # unscored records. Wait and redo the whole fold; give up loudly.
            for attempt in range(1, FOLD_MAX_ATTEMPTS + 1):
                fold_result = run_fold(
                    fold=fold, model_key=model_key, strategy=strategy,
                    k_shot=k_shot, max_tokens=max_tokens, temperature=temperature,
                    examples_override=examples,
                )
                n_err = sum(1 for r in fold_result["raw_responses"] if r.get("error"))
                if n_err == 0:
                    break
                logger.warning(
                    f"  Fold {seed}/{fold_idx}: {n_err} failed calls — not saved; "
                    f"retry {attempt}/{FOLD_MAX_ATTEMPTS} in {FOLD_RETRY_WAIT_S}s"
                )
                if attempt == FOLD_MAX_ATTEMPTS:
                    raise RuntimeError(
                        f"{dataset_name}/{model_key} fold {seed}/{fold_idx}: {n_err} failed "
                        f"calls after {FOLD_MAX_ATTEMPTS} attempts; fold not saved"
                    )
                time.sleep(FOLD_RETRY_WAIT_S)
            # Replace existing fold entry if present (avoids duplicates on re-run)
            experiment_data["fold_results"] = [
                fr for fr in experiment_data["fold_results"]
                if not (fr["seed"] == seed and fr["fold_idx"] == fold_idx)
            ]
            experiment_data["fold_results"].append(fold_result)

            with open(result_path, "w") as f:
                json.dump(experiment_data, f, indent=2, default=str)

            binary = fold_result["metrics"].get("binary_metrics", {})
            threshold = fold_result["metrics"].get("threshold_metrics")
            t_wss = threshold["wss_at_95"] if threshold else "N/A"
            logger.info(
                f"  Fold {seed}/{fold_idx}: recall={binary.get('recall', 'N/A'):.3f}, "
                f"thr_WSS@95={t_wss}, cost=${fold_result['cost']['total_cost_usd']:.4f}"
            )

    else:
        # ZS/CoT: single pass on full dataset, then post-hoc fold slicing
        logger.info(
            f"Running {dataset_name} | {model_key} | {strategy} | {feature} | "
            f"single pass + post-hoc 10×2 fold | {len(all_texts)} papers"
        )

        # Check if single pass already done
        if resume and _fold_result_exists(result_path, -1, -1):
            logger.info("  Skipping single pass (already done)")
        else:
            # Run single pass on full dataset
            fold = FoldData(
                train_texts=[], train_labels=[],
                test_texts=all_texts, test_labels=all_labels,
                dataset_name=dataset_name, feature=feature,
                seed=-1, fold_idx=-1,  # sentinel for "full dataset"
            )

            # Single pass over the whole dataset can be tens of thousands of
            # papers / many hours, so checkpoint it (see _save_checkpoint).
            ckpt_path = result_path.with_suffix(".checkpoint.json")

            # Never persist a full pass containing failed calls: put the good
            # records back into the checkpoint and re-run only the failed ones
            # (run_fold resumes from the checkpoint and recomputes cost over all
            # final records, so nothing is double-counted).
            for attempt in range(1, FOLD_MAX_ATTEMPTS + 1):
                full_result = run_fold(
                    fold=fold, model_key=model_key, strategy=strategy,
                    max_tokens=max_tokens, temperature=temperature,
                    checkpoint_path=ckpt_path,
                )
                resp = full_result["raw_responses"]
                n_err = sum(1 for r in resp if r.get("error"))
                if n_err == 0:
                    break
                logger.warning(
                    f"  Full pass: {n_err} failed calls — not saved; re-running only "
                    f"those (attempt {attempt}/{FOLD_MAX_ATTEMPTS}) in {FOLD_RETRY_WAIT_S}s"
                )
                if attempt == FOLD_MAX_ATTEMPTS:
                    raise RuntimeError(
                        f"{dataset_name}/{model_key}: {n_err} failed calls after "
                        f"{FOLD_MAX_ATTEMPTS} attempts; full pass not saved"
                    )
                _save_checkpoint(
                    ckpt_path, [None if r.get("error") else r for r in resp], len(resp)
                )
                time.sleep(FOLD_RETRY_WAIT_S)

            # Store the full-dataset result
            experiment_data["full_pass"] = full_result

            # Clear any stale fold_results from previous runs before recomputing
            experiment_data["fold_results"] = []

            # Now slice into 10×2 folds using the same indices as encoder paper
            all_responses = full_result["raw_responses"]
            all_predictions = [r["predicted"] for r in all_responses]
            all_scores = [r.get("relevance_score") for r in all_responses]

            for seed, fold_idx, _, test_idxs in fold_defs:
                fold_labels = [all_labels[i] for i in test_idxs]
                fold_preds = [all_predictions[i] for i in test_idxs]
                fold_scores = [all_scores[i] for i in test_idxs]

                fold_metrics = compute_all_metrics(
                    fold_labels, fold_preds, scores=fold_scores
                )

                experiment_data["fold_results"].append({
                    "seed": seed,
                    "fold_idx": fold_idx,
                    "n_test": len(test_idxs),
                    "metrics": fold_metrics,
                    # Cost is for the full pass, not per fold
                    "cost": {"total_cost_usd": 0, "total_tokens_in": 0,
                             "total_tokens_out": 0, "total_calls": 0,
                             "avg_latency_ms": 0, "errors": 0},
                })

            # Save after slicing
            with open(result_path, "w") as f:
                json.dump(experiment_data, f, indent=2, default=str)

            # The pass is durably in the result file now; drop the checkpoint.
            ckpt_path.unlink(missing_ok=True)

            binary = full_result["metrics"].get("binary_metrics", {})
            threshold = full_result["metrics"].get("threshold_metrics")
            t_wss = threshold["wss_at_95"] if threshold else "N/A"
            logger.info(
                f"  Full pass: recall={binary.get('recall', 'N/A'):.3f}, "
                f"thr_WSS@95={t_wss}, cost=${full_result['cost']['total_cost_usd']:.4f}"
            )

    # Compute aggregate metrics across 20 folds
    fold_metrics = [fr["metrics"] for fr in experiment_data["fold_results"]]
    if fold_metrics:
        experiment_data["aggregate_metrics"] = aggregate_fold_metrics(fold_metrics)

    # Compute total cost
    if has_examples:
        total_cost_data = {
            "total_cost_usd": sum(
                fr["cost"]["total_cost_usd"] for fr in experiment_data["fold_results"]
            ),
            "total_tokens_in": sum(
                fr["cost"]["total_tokens_in"] for fr in experiment_data["fold_results"]
            ),
            "total_tokens_out": sum(
                fr["cost"]["total_tokens_out"] for fr in experiment_data["fold_results"]
            ),
            "total_calls": sum(
                fr["cost"]["total_calls"] for fr in experiment_data["fold_results"]
            ),
        }
    else:
        fp = experiment_data.get("full_pass", {}).get("cost", {})
        total_cost_data = {
            "total_cost_usd": fp.get("total_cost_usd", 0),
            "total_tokens_in": fp.get("total_tokens_in", 0),
            "total_tokens_out": fp.get("total_tokens_out", 0),
            "total_calls": fp.get("total_calls", 0),
        }
    experiment_data["cost_summary"] = total_cost_data

    # Final save
    with open(result_path, "w") as f:
        json.dump(experiment_data, f, indent=2, default=str)

    agg = experiment_data["aggregate_metrics"]
    t = agg.get("threshold", {})
    b = agg.get("binary", {})
    logger.info(
        f"Experiment complete: {dataset_name}/{model_key}/{strategy}/{feature}\n"
        f"  Threshold WSS@95: {t.get('avg_wss_at_95', 'N/A')} (avg across 20 folds)\n"
        f"  Binary recall:    {b.get('avg_recall', 'N/A')}\n"
        f"  Total cost:       ${total_cost_data['total_cost_usd']:.4f}"
    )

    return experiment_data
