#!/bin/sh
# Experiment 4 in one go, for one dataset: pick the tail synthetic images that go back into the
# generator's training set (once filtered by the verifier, once unfiltered), train one second-round
# generator for each, sample and evaluate their pools, and compare the three pools downstream.
#   sh scripts/round2.sh <dataset tag> [generator steps] [pool images per class]
#   sh scripts/round2.sh pathmnist_lt100 100000 8000
# Needs the round-1 pool. Resumes like round1.sh and takes the same optional environment variables, plus
#   VARIANTS="filtered"           only this branch ("filtered", "unfiltered" or both, the default);
#                                 two jobs or GPUs can each take one branch
#   TARGET=N                      top every smaller class up to N images for the second round (default 500)
#   ALLOC, BUDGET_MULT, SELECT    settings of the downstream comparison (default topup, 2, classwise)
set -e
TAG=${1:?dataset tag}
STEPS=${2:-100000}
PER_CLASS=${3:-8000}
R=runs/$TAG
D=data/$TAG.npz
[ -f "$R/pool_r1.npz" ] || { echo "no round-1 pool for $TAG: train and sample it first"; exit 1; }
. "$(dirname "$0")/lock.sh"

for V in ${VARIANTS:-filtered unfiltered}; do
    case $V in
        filtered) SEL=global; G=gen_r2; P=pool_r2 ;;
        unfiltered) SEL=none; G=gen_r2u; P=pool_r2u ;;
        *) echo "unknown variant $V"; exit 1 ;;
    esac
    take_lock "$R/$G" "$TAG round 2 ($V)" || continue
    [ -f "$R/round2_$V.npz" ] || python scripts/make_round2.py --data "$D" --pool "$R/pool_r1.npz" --exp_dir "$R/exp" \
        --target "${TARGET:-500}" --select "$SEL" --out "$R/round2_$V.npz" ${CLF_STEPS:+--clf_steps $CLF_STEPS}
    python scripts/train_generator.py --data "$D" --extra "$R/round2_$V.npz" --out "$R/$G" --steps "$STEPS" \
        --snapshot_every 25000 --ckpt_every "${CKPT_EVERY:-5000}" ${COMPILE:+--compile} ${WIDTH:+--width $WIDTH}
    [ -f "$R/$P.npz" ] || python scripts/sample_pool.py --gen "$R/$G" --per_class "$PER_CLASS" --out "$R/$P.npz" \
        ${DDIM_STEPS:+--ddim_steps $DDIM_STEPS}
    [ -f "$R/${P}_eval.json" ] || python scripts/evaluate_synthetic.py --data "$D" --pool "$R/$P.npz" \
        --out "$R/${P}_eval.json" ${CLF_STEPS:+--oracle_steps $CLF_STEPS}
    release_lock
done

if [ -f "$R/pool_r2.npz" ] && [ -f "$R/pool_r2u.npz" ]; then
    take_lock "$R/exp4" "$TAG experiment 4" || exit 0
    python scripts/run_experiment.py --data "$D" --pool "$R/pool_r1.npz" --pool2 "$R/pool_r2.npz" --pool3 "$R/pool_r2u.npz" \
        --out "$R/exp" --exp exp4 --seeds 0 1 2 --alloc "${ALLOC:-topup}" --budget_mult "${BUDGET_MULT:-2}" \
        --select "${SELECT:-classwise}" --jobs "${EXP_JOBS:-1}" ${CLF_STEPS:+--clf_steps $CLF_STEPS}
    echo ROUND2_DONE
else
    echo "the other branch is not finished yet; experiment 4 will run once both pools exist"
fi
