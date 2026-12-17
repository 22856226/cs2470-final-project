"""Experiment 4: pick the synthetic images that are added to the generator's training set
for the second round.

Every class with fewer than --target real images is topped up to --target with synthetic
images of that class. --select decides which ones:
  classwise / global   only images that pass the verifier (controlled second round)
  none                 the first images of the pool, unfiltered (uncontrolled second round)

  python scripts/make_round2.py --data data/pathmnist_lt100.npz --pool runs/pathmnist_lt100/pool_r1.npz \
      --exp_dir runs/pathmnist_lt100/exp --target 500 --select global --out runs/pathmnist_lt100/round2_filtered.npz
  python scripts/train_generator.py --data data/pathmnist_lt100.npz --extra runs/pathmnist_lt100/round2_filtered.npz \
      --out runs/pathmnist_lt100/gen_r2 --steps 100000
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medsyn import data, experiment, selection  # noqa: E402
from medsyn.utils import load_json, log, save_npz  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--exp_dir", required=True, help="experiment directory (verifier and scores are cached there)")
    p.add_argument("--out", required=True)
    p.add_argument("--target", type=int, default=500, help="top every smaller class up to this many images")
    p.add_argument("--select", default="global", choices=selection.RULES)
    p.add_argument("--score", default="conf")
    p.add_argument("--keep_ratio", type=float, default=0.5)
    p.add_argument("--clf_steps", type=int, default=6000)
    a = p.parse_args()

    meta = load_json(os.path.splitext(a.data)[0] + ".json")
    ctx = experiment.Context(data.load(a.data), meta, a.exp_dir, a.clf_steps)
    ctx.add_pool("r1", a.pool)
    targets = np.maximum(0, a.target - ctx.counts)
    scores = ctx.scores("r1", a.score) if a.select != "none" else [np.zeros(len(x)) for x in ctx.pools["r1"]["x"]]
    chosen = selection.select(scores, targets, ctx.counts, a.select, keep_ratio=a.keep_ratio)
    images = np.concatenate([ctx.pools["r1"]["x"][c][idx] for c, idx in chosen.items() if len(idx)])
    labels = np.concatenate([np.full(len(idx), c, dtype=np.int64) for c, idx in chosen.items() if len(idx)])
    save_npz(a.out, images=images, labels=labels)
    log(f"wrote {a.out}: added per class {targets.tolist()} (select={a.select})")


if __name__ == "__main__":
    main()
