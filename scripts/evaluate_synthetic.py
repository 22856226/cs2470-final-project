"""Quality, diversity and copying of a synthetic pool, class by class.

  python scripts/evaluate_synthetic.py --data data/pathmnist_lt100.npz --pool runs/pathmnist_lt100/pool_r1.npz \
      --out runs/pathmnist_lt100/pool_r1_eval.json

Per class it reports
  precision        share of synthetic images inside the real training manifold (quality)
  recall_train     share of real training images covered by the synthetic images (diversity)
  recall_heldout   share of real images the generator never saw that are covered -- only for
                   datasets with held-out data; this is the "did it learn anything beyond
                   its own training images" number
  copy_ratio       about 1 = as far from the training set as new real images; near 0 = copies
  oracle_agree     share of synthetic images an oracle classifier (trained on all real data)
                   assigns to the intended class -- only with held-out data
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medsyn import classifier, data, metrics  # noqa: E402
from medsyn.utils import get_device, load_json, log, save_json, to_float  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per_class", type=int, default=2000, help="synthetic images per class to evaluate")
    p.add_argument("--max_real", type=int, default=3000, help="cap on real images per class")
    p.add_argument("--oracle_steps", type=int, default=6000)
    a = p.parse_args()

    d = data.load(a.data)
    meta = load_json(os.path.splitext(a.data)[0] + ".json")
    k = len(meta["classes"])
    pool = np.load(a.pool)
    feat = metrics.FeatureNet(get_device())
    has_held = len(d["heldout_y"]) > 0
    rng = np.random.default_rng(0)

    oracle = None
    if has_held:
        log("training the oracle classifier on all real training data")
        x_all = torch.cat([to_float(d["train_x"]), to_float(d["heldout_x"])])
        y_all = torch.from_numpy(np.concatenate([d["train_y"], d["heldout_y"]])).long()
        oracle = classifier.train(x_all, y_all, k, cfg={"steps": a.oracle_steps, "seed": 0})

    rows = []
    for c in range(k):
        syn = to_float(pool["images"][pool["labels"] == c][: a.per_class])
        tr = to_float(d["train_x"][d["train_y"] == c][: a.max_real])
        syn_f, tr_f = feat(syn), feat(tr)
        prec, rec_tr = metrics.precision_recall(tr_f, syn_f)
        row = {"class": c, "name": meta["classes"][c], "n_train": int((d["train_y"] == c).sum()),
               "precision": prec, "recall_train": rec_tr}
        held_f = None
        if has_held:
            idx = np.flatnonzero(d["heldout_y"] == c)
            idx = rng.permutation(idx)[: a.max_real]
            held_f = feat(to_float(d["heldout_x"][idx]))
            row["recall_heldout"] = metrics.precision_recall(held_f, syn_f)[1]
            pred = classifier.predict(oracle, syn).argmax(1).numpy()
            row["oracle_agree"] = float((pred == c).mean())
        row["copy_ratio"] = metrics.copy_ratio(tr_f, syn_f, held_f)
        rows.append(row)
        log("  ".join(f"{key}={val:.3f}" if isinstance(val, float) else f"{key}={val}" for key, val in row.items()))
    save_json({"pool": a.pool, "per_class": rows}, a.out)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
