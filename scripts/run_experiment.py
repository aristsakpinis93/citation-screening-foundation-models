#!/usr/bin/env python3
"""CLI entry point for running citation screening experiments."""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from citation_screening.data import ALL_DATASETS
from citation_screening.experiment import run_experiment
from citation_screening.inference import CredentialError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

STRATEGIES = ["zero_shot", "few_shot", "cot", "cot_few_shot"]
FEATURES = ["title", "abstract"]


def main():
    parser = argparse.ArgumentParser(
        description="Run citation screening experiments with foundation models"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model key from config/models.yaml (e.g., claude_sonnet_46)",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help=(
            "Dataset name (e.g., ACEInhibitors, BPA) or 'all' for all datasets, "
            "'cohen' for Cohen benchmark, 'swift' for SWIFT benchmark"
        ),
    )
    parser.add_argument(
        "--strategy",
        default="zero_shot",
        choices=STRATEGIES,
        help="Prompting strategy (default: zero_shot)",
    )
    parser.add_argument(
        "--feature",
        default="abstract",
        choices=FEATURES,
        help="Input feature (default: abstract)",
    )
    parser.add_argument(
        "--k-shot",
        type=int,
        default=3,
        help="Number of few-shot examples (default: 3)",
    )
    parser.add_argument(
        "--n-iterations",
        type=int,
        default=10,
        help="Number of cross-validation iterations (default: 10)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max output tokens per LLM call (default: 256)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LLM temperature (default: 0.0)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not resume from previous results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print experiment config without running",
    )

    args = parser.parse_args()

    # Resolve dataset list
    from citation_screening.data import COHEN_DATASETS, SWIFT_DATASETS

    if args.dataset == "all":
        datasets = list(ALL_DATASETS.keys())
    elif args.dataset == "cohen":
        datasets = list(COHEN_DATASETS.keys())
    elif args.dataset == "swift":
        datasets = list(SWIFT_DATASETS.keys())
    else:
        if args.dataset not in ALL_DATASETS:
            logger.error(
                f"Unknown dataset: {args.dataset}. "
                f"Available: {list(ALL_DATASETS.keys())}"
            )
            sys.exit(1)
        datasets = [args.dataset]

    if args.dry_run:
        print(f"Model:      {args.model}")
        print(f"Datasets:   {datasets} ({len(datasets)} total)")
        print(f"Strategy:   {args.strategy}")
        print(f"Feature:    {args.feature}")
        print(f"K-shot:     {args.k_shot}")
        print(f"Iterations: {args.n_iterations}")
        print(f"Max tokens: {args.max_tokens}")
        print(f"Temp:       {args.temperature}")
        print(f"Resume:     {not args.no_resume}")
        return

    for dataset_name in datasets:
        logger.info(f"\n{'='*60}")
        logger.info(f"Starting: {dataset_name} / {args.model} / {args.strategy}")
        logger.info(f"{'='*60}")

        try:
            result = run_experiment(
                dataset_name=dataset_name,
                model_key=args.model,
                strategy=args.strategy,
                feature=args.feature,
                k_shot=args.k_shot,
                n_iterations=args.n_iterations,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                resume=not args.no_resume,
            )

            agg = result.get("aggregate_metrics", {}).get("threshold", {})
            cost = result.get("cost_summary", {})
            logger.info(
                f"Result: WSS@95={agg.get('avg_wss_at_95', 'N/A')}, "
                f"AWSS@95={agg.get('avg_awss_at_95', 'N/A')}, "
                f"nWSS@95={agg.get('avg_nwss_at_95', 'N/A')}, "
                f"Cost=${cost.get('total_cost_usd', 0):.4f}"
            )

        except CredentialError as e:
            # Credentials are process-wide: every remaining dataset would fail the
            # same way. Exit non-zero instead of grinding through the queue against
            # dead credentials (progress is checkpointed, so a restart resumes).
            logger.error(
                f"Credential failure on {dataset_name}: {e}\n"
                f"Refresh AWS credentials and re-run — completed papers "
                f"are checkpointed and will be resumed, not repeated."
            )
            sys.exit(2)

        except Exception as e:
            logger.error(f"Failed on {dataset_name}: {e}", exc_info=True)
            continue


if __name__ == "__main__":
    main()
