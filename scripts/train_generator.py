"""Train the class-conditional DDPM on the (long-tailed) training set.

  python scripts/train_generator.py --data data/pathmnist_lt100.npz --out runs/pathmnist_lt100/gen_r1 --steps 100000

Re-running the same command resumes from the last checkpoint.
--extra adds synthetic images to the generator's training set (experiment 4, second round).
--unconditional trains without labels (for the CIFAR recursive-training project).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medsyn import diffusion  # noqa: E402
from medsyn.utils import load_json, log, save_json, to_float  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=diffusion.DEFAULTS["steps"])
    p.add_argument("--width", type=int, default=diffusion.DEFAULTS["width"])
    p.add_argument("--batch_size", type=int, default=diffusion.DEFAULTS["batch_size"])
    p.add_argument("--lr", type=float, default=diffusion.DEFAULTS["lr"])
    p.add_argument("--sampler", default="instance", choices=["instance", "sqrt", "class_balanced"])
    p.add_argument("--flips", default="hv", choices=["hv", "h", "none"])
    p.add_argument("--ckpt_every", type=int, default=diffusion.DEFAULTS["ckpt_every"])
    p.add_argument("--snapshot_every", type=int, default=0,
                   help="also keep the weights every N steps (ema_step<N>.pt) to compare training lengths")
    p.add_argument("--extra", default=None, help="npz with images/labels to add to the training set")
    p.add_argument("--unconditional", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile the network (faster on NVIDIA GPUs)")
    p.add_argument("--checkpoint-rng", action="store_true", help="save and restore noise sampling state on resume")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    meta = load_json(os.path.splitext(a.data)[0] + ".json")
    with np.load(a.data, allow_pickle=False) as dataset:
        x, y = dataset["train_x"], dataset["train_y"]
    if a.extra:
        e = np.load(a.extra)
        x, y = np.concatenate([x, e["images"]]), np.concatenate([y, e["labels"]])
        log(f"added {len(e['labels'])} extra images from {a.extra}")
    k = 0 if a.unconditional else len(meta["classes"])
    cfg = dict(n_classes=k, width=a.width, steps=a.steps, batch_size=a.batch_size, lr=a.lr,
               sampler=a.sampler, flips=a.flips, ckpt_every=a.ckpt_every, snapshot_every=a.snapshot_every, seed=a.seed,
               compile=a.compile, checkpoint_rng=a.checkpoint_rng)
    os.makedirs(a.out, exist_ok=True)
    save_json({"args": vars(a), "train_counts": np.bincount(y, minlength=len(meta["classes"])).tolist()},
              os.path.join(a.out, "run.json"))
    diffusion.train(to_float(x), torch.from_numpy(y), a.out, cfg)
    log("done")


if __name__ == "__main__":
    main()
