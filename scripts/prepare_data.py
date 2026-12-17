"""Download a MedMNIST dataset and write the prepared .npz used by every other script.

  python scripts/prepare_data.py --dataset pathmnist --lt_n_max 5000 --lt_imbalance 100
  python scripts/prepare_data.py --dataset dermamnist

  # the same long tail with other classes in the rare positions (labels listed from largest to smallest)
  python scripts/prepare_data.py --dataset pathmnist --lt_n_max 5000 --lt_imbalance 100 \
      --class_order 0 1 2 3 4 6 7 8 5 --suffix o1
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medsyn import data  # noqa: E402
from medsyn.utils import log  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=sorted(data.DATASETS))
    p.add_argument("--data_dir", default="data")
    p.add_argument("--lt_n_max", type=int, default=None, help="largest class size; omit to keep the natural distribution")
    p.add_argument("--lt_imbalance", type=float, default=100.0, help="largest class / smallest class")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--class_order", nargs="+", type=int, default=None,
                   help="labels from the largest to the smallest class (default: 0, 1, 2, ...)")
    p.add_argument("--suffix", default=None, help="appended to the output name, e.g. o1 -> pathmnist_lt100_o1")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    tag = a.dataset if a.lt_n_max is None else f"{a.dataset}_lt{int(a.lt_imbalance)}"
    if a.suffix:
        tag += "_" + a.suffix
    out = a.out or os.path.join(a.data_dir, f"{tag}.npz")
    meta = data.prepare(a.dataset, a.data_dir, out, a.lt_n_max, a.lt_imbalance, class_order=a.class_order, seed=a.seed)
    log(f"wrote {out}")
    for split, counts in meta["counts"].items():
        log(f"  {split:8s} total={sum(counts):6d}  per class={counts}")


if __name__ == "__main__":
    main()
