#!/bin/bash
# CoT at max_tokens=1024 for one logprob model: stage 1 (reasoning) for all
# datasets, then stage 2 (decision scoring). Output: results_cot1024/. Usage: run_cot1024.sh <model> <tier> <cap> [datasets]
cd "$(dirname "$0")/.."
m=$1 tier=$2 cap=$3 ds=${4:-all}
export SCREENING_RESULTS_DIR=results_cot1024 SERVICE_TIER=$tier MAX_TOKENS=1024 MAX_COST_PER_MODEL=$cap SCREENING_CONCURRENCY=${SCREENING_CONCURRENCY:-128}
echo "$(date '+%F %T') STAGE1 START $m tier=$tier"
python3 scripts/run_logprob_models.py "$m" cot "$ds" abstract
echo "$(date '+%F %T') STAGE2 START $m"
if [ "$ds" = "all" ]; then python3 scripts/score_cot_results.py --model "$m"
else IFS=','; for d in $ds; do python3 scripts/score_cot_results.py --model "$m" --dataset "$d"; done; fi
echo "$(date '+%F %T') CHAIN DONE $m"
