#!/usr/bin/env python3
"""Derive train-row replay weights from matched G1/current EMA epsilon probes.

weights are unnormalized within each real class (1 or 3). Keep class and
real/synthetic draws fixed when consuming these weights. Only train_x/train_y
are opened. By default every real class below the feedback target is probed.
"""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dec6_forgetting import (ROOT, NOISE_REPEATS, TIMES, array_hash, denoising_probe,
                              file_sha, get_device, stage, write_atomic)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--base-gen", type=Path, required=True, help="G1 directory with ema.pt")
    p.add_argument("--current-gen", type=Path, required=True, help="G2 (or subsequent) directory with ema.pt")
    p.add_argument("--out", type=Path, help="NPZ containing weights in original full train row order")
    p.add_argument("--work-dir", type=Path, default=ROOT / "runs/research_dec6")
    p.add_argument("--classes", nargs="+", type=int, help="optional subset of real tail classes")
    p.add_argument("--topup-target", type=int, default=500)
    p.add_argument("--probe-all", action="store_true", help="also compute MSE for head images; their weight stays 1")
    p.add_argument("--seed", type=int, default=620613, help="fixed noise probe seed")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"))
    args = p.parse_args()
    if args.seed < 0 or min(args.batch_size, args.topup_target) < 1:
        p.error("positive sizes and nonnegative seed are required")
    with np.load(args.data, allow_pickle=False) as d:
        x, y = d["train_x"], d["train_y"].reshape(-1)
    if not len(y) or len(x) != len(y) or y.dtype.kind not in "iu" or x.dtype != np.uint8 or x.shape[1:] != (32,32,3):
        raise ValueError("Expected RGB uint8 training images and integer class labels")
    classes, counts = np.unique(y, return_counts=True)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Non-contiguous training class IDs")
    tail = sorted(int(c) for c in classes[counts < args.topup_target])
    chosen = tail if args.classes is None else sorted(args.classes)
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen).issubset(tail):
        raise ValueError(f"Choose a nonempty subset of the real tail classes {tail}")
    device = torch.device(args.device) if args.device else get_device()
    gen_paths = {"base": args.base_gen, "current": args.current_gen}
    hashes = {k: file_sha(path / "ema.pt") for k, path in gen_paths.items()}
    if hashes["base"] == hashes["current"]:
        raise ValueError("The two generations must use distinct EMA weights")
    cfg = dict(version="dec6-replay-weight-v1", dataset=args.data.stem, train_x_sha256=array_hash(x),
               train_y_sha256=array_hash(y), ema_sha256=hashes, seed=args.seed, steps=TIMES,
               replicates=NOISE_REPEATS, target=args.topup_target, tail_classes=chosen,
               probe_all=args.probe_all, batch_size=args.batch_size, device=str(device),
               code_sha256=file_sha(Path(__file__)), probe_code_sha256=file_sha(Path(__file__).with_name("dec6_forgetting.py")))
    ident = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    dest = args.out or (args.work_dir / "replay" / args.data.stem / hashes["current"][:12] / "weights.npz")
    if dest.suffix != ".npz":
        p.error("--out must use .npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as saved:
                if saved["fingerprint"].item() != ident:
                    raise ValueError(f"{dest} belongs to different inputs. Choose another --out.")
            print(f"Reusing {dest}", flush=True)
            return
        scratch = dest.parent / (dest.stem + ".probes") / ident
        mse = {key: np.full(len(y), np.nan, dtype=np.float64) for key in gen_paths}
        weights = np.ones(len(y), dtype=np.float32)
        probed = np.zeros(len(y), dtype=bool)
        for cls in (classes.tolist() if args.probe_all else chosen):
            indices = np.flatnonzero(y == cls)
            real = dict(anchor_x=x[indices], anchor_id=indices, n_classes=len(classes))
            for key, path in gen_paths.items():
                cache = scratch / f"c{cls}_{key}.npz"
                val = stage(cache, ident, lambda: denoising_probe(path, real, cls, args.seed, device, args.batch_size))
                mse[key][indices] = val["mse"].mean(axis=(1, 2), dtype=np.float64)
            probed[indices] = True
            delta = mse["current"][indices] - mse["base"][indices]
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite denoising loss")
            if cls in chosen:
                ordered = np.lexsort((indices, -delta))[:math.ceil(.2 * len(indices))]
                weights[indices[ordered[delta[ordered] > 0]]] = 3
            print(f"class {cls}: {len(indices)} probes, {(weights[indices] == 3).sum()} selected", flush=True)
        write_atomic(dest, dict(weights=weights, labels=y, train_row=np.arange(len(y)), probed=probed,
                     base_mse=mse["base"], current_mse=mse["current"], delta_mse=mse["current"]-mse["base"],
                     fingerprint=ident, metadata=json.dumps(cfg, sort_keys=True)), archive=True)
        print(dest, flush=True)


if __name__ == "__main__":
    main()
