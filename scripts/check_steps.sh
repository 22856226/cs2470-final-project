#!/bin/sh
# How long should the generator train? Compare the weights saved every 25,000 steps: for each one,
# sample a small pool, evaluate it per class (quality, coverage, copying) and train the
# "real + synthetic, balanced" classifier (condition A3) on it.
#   sh scripts/check_steps.sh <dataset tag> [pool images per class]
# Results: runs/<tag>/steps/pool_s<N>_eval.json and runs/<tag>/steps/exp_s<N>/results.jsonl.
# The final weights are covered by round 1 (pool_r1_eval.json and exp/results.jsonl).
set -e
TAG=${1:?dataset tag}
PER_CLASS=${2:-5000}
R=runs/$TAG
D=data/$TAG.npz
. "$(dirname "$0")/lock.sh"
take_lock "$R/steps" "$TAG step check" || exit 0

for S in ${SNAPSHOTS:-25000 50000 75000}; do
    [ -f "$R/gen_r1/ema_step$S.pt" ] || { echo "no snapshot at step $S, skipping"; continue; }
    P=$R/steps/pool_s$S
    [ -f "$P.npz" ] || python scripts/sample_pool.py --gen "$R/gen_r1" --snapshot "$S" --per_class "$PER_CLASS" --out "$P.npz" \
        ${DDIM_STEPS:+--ddim_steps $DDIM_STEPS}
    [ -f "${P}_eval.json" ] || python scripts/evaluate_synthetic.py --data "$D" --pool "$P.npz" --out "${P}_eval.json" \
        ${CLF_STEPS:+--oracle_steps $CLF_STEPS}
    python scripts/run_experiment.py --data "$D" --pool "$P.npz" --out "$R/steps/exp_s$S" --exp exp1 --conds A3 \
        --seeds 0 1 2 --jobs "${EXP_JOBS:-1}" ${CLF_STEPS:+--clf_steps $CLF_STEPS}
done
echo STEPS_DONE
