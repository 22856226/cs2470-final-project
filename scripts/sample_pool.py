"""Generate the pool of synthetic images that every experiment condition draws from.

  python scripts/sample_pool.py --gen runs/pathmnist_lt100/gen_r1 --per_class 15000 --out runs/pathmnist_lt100/pool_r1.npz

The pool holds `per_class` images for every class, stored class by class in generation
order, so "the first m images of class c" is always the same unfiltered random sample.
"""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medsyn import diffusion  # noqa: E402
from medsyn.utils import load_json, log, save_json, save_npz  # noqa: E402


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def checkpointed_pool(a, unet, k, labels):
    folder = Path(a.out + '.batches')
    folder.mkdir(parents=True, exist_ok=True)
    weights = Path(a.gen) / ('ema.pt' if a.snapshot is None else f'ema_step{a.snapshot}.pt')
    recipe = dict(weights_sha256=file_sha(weights), classes=k, per_class=a.per_class, seed=a.seed,
                  batch_size=a.batch_size, ddim_steps=a.ddim_steps, guidance=a.guidance,
                  scheduler=diffusion.SCHEDULE, sampler_sha256=file_sha(diffusion.__file__))
    with (folder / 'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = str(folder / 'recipe.json')
        if os.path.exists(protocol):
            if load_json(protocol) != recipe:
                raise ValueError(f'Existing pool checkpoints use another recipe: {folder}')
        elif os.path.exists(a.out):
            raise ValueError(f'Output predates pool checkpoints: {a.out}')
        else:
            save_json(recipe, protocol)
        receipt = str(folder / 'complete.json')
        if os.path.exists(receipt) and os.path.isfile(a.out) and file_sha(a.out) == load_json(receipt)['sha256']:
            return
        total = len(labels)
        generator = torch.Generator().manual_seed(a.seed)
        images = np.empty((total, 32, 32, 3), dtype=np.uint8)
        for start in range(0, total, a.batch_size):
            end = min(start + a.batch_size, total)
            chunk = str(folder / f'batch_{start:08d}.npz')
            if os.path.isfile(chunk):
                with np.load(chunk, allow_pickle=False) as saved:
                    images[start:end] = saved['images']
                    generator.set_state(torch.from_numpy(saved['rng_state']))
                continue
            images[start:end] = diffusion.sample(unet, k, labels=labels[start:end] if k else None, n=end-start,
                                                  ddim_steps=a.ddim_steps, guidance=a.guidance, batch_size=a.batch_size,
                                                  noise_generator=generator, progress=False)
            save_npz(chunk, images=images[start:end], rng_state=generator.get_state().numpy())
            log(f'checkpointed {end}/{total}')
        save_npz(a.out, images=images, labels=labels)
        save_json(dict(sha256=file_sha(a.out), count=total), receipt)
        log(f'wrote {a.out}: {images.shape}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gen", required=True, help="generator run directory (contains ema.pt)")
    p.add_argument("--out", required=True)
    p.add_argument("--per_class", type=int, default=15000)
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=None,
                   help="default: 2000 on an NVIDIA GPU, 250 elsewhere (large batches are very slow on a Mac)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--snapshot", type=int, default=None, help="use ema_step<N>.pt instead of the final weights")
    p.add_argument("--checkpoint-batches", action="store_true", default=os.environ.get("MEDSYN_POOL_CHECKPOINT") == "1",
                   help="retain each completed DDIM batch and its random-number state for exact resume")
    a = p.parse_args()

    unet, cfg = diffusion.load_ema(a.gen, snapshot=a.snapshot)
    if a.batch_size is None:
        a.batch_size = 2000 if next(unet.parameters()).is_cuda else 250
    k = cfg["n_classes"]
    if a.checkpoint_batches:
        labels = np.repeat(np.arange(k), a.per_class) if k else np.full(a.per_class, -1, dtype=np.int64)
        return checkpointed_pool(a, unet, k, labels)
    if k == 0:
        images = diffusion.sample(unet, 0, n=a.per_class, ddim_steps=a.ddim_steps, batch_size=a.batch_size, seed=a.seed)
        labels = np.full(len(images), -1, dtype=np.int64)
    else:
        labels = np.repeat(np.arange(k), a.per_class)
        images = diffusion.sample(unet, k, labels, ddim_steps=a.ddim_steps, guidance=a.guidance,
                                  batch_size=a.batch_size, seed=a.seed)
    save_npz(a.out, images=images, labels=labels)
    log(f"wrote {a.out}: {images.shape}")


if __name__ == "__main__":
    main()
