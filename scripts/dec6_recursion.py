"""Paired class/source sampling for the recursive MedSyn comparison."""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsyn import classifier, diffusion
from medsyn.utils import get_device, load_json, save_json, save_npz, to_float


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(2**20), b''):
            h.update(buf)
    return h.hexdigest()


def tune_ids(y):
    rng = np.random.default_rng(620612)
    return np.concatenate([rng.permutation(ix)[:len(ix)//2]
                           for c in np.unique(y) for ix in [np.flatnonzero(y == c)]])


def distances(anchor, reference, k, self_reference=False):
    parts = []
    for start in range(0, len(anchor), 256):
        d = 1.0 - anchor[start:start+256] @ reference.T
        if self_reference:
            ids = torch.arange(len(d), device=d.device)
            d[ids, start+ids] = float('inf')
        parts.append(d.topk(k, largest=False).values.mean(1).cpu().numpy())
    return np.concatenate(parts)


def feedback(x, y, vx, vy, a, target):
    with np.load(a.pool, allow_pickle=False) as pool:
        pool_x, pool_y = pool['images'], pool['labels'].reshape(-1)
    dev = get_device()
    ver = classifier.build(len(target)).to(dev)
    ver.load_state_dict(torch.load(a.verifier, map_location=dev, weights_only=True))
    ver.eval()
    rng = np.random.default_rng(a.select_seed)
    chosen, stats = [], []
    for c, dose in enumerate(target):
        if dose == 0:
            continue
        known = x[y == c]
        k = min(5, len(known)-1)
        if k < 1: raise ValueError(f'class {c} has no same-class neighbours')
        q10 = float(np.quantile(torch.softmax(classifier.predict(ver, to_float(vx[vy == c])), dim=1)[:, c].numpy(), .10))
        fi = F.normalize(classifier.embed(ver, to_float(known))).to(dev)
        d95 = float(np.quantile(distances(fi, fi, k, True), .95))
        ids = np.flatnonzero(pool_y == c)
        images = to_float(pool_x[ids])
        pred = classifier.predict(ver, images)
        dist = distances(F.normalize(classifier.embed(ver, images)).to(dev), fi, k)
        accept = ((pred.argmax(1).numpy() == c) &
                  (torch.softmax(pred, dim=1)[:, c].numpy() >= q10) & (dist <= d95))
        candidates = rng.permutation(ids[accept])
        seen = {row.tobytes() for row in x[y == c]}
        selected = []
        for ix in candidates:
            b = pool_x[ix].tobytes()
            if b in seen: continue
            seen.add(b)
            selected.append(int(ix))
            if len(selected) == dose: break
        if len(selected) != dose:
            raise ValueError(f'class {c}, eligible unique {len(selected)} < {dose}; expand pool uniformly before comparisons')
        chosen.extend(selected)
        stats.append(dict(c=c, dose=int(dose), passed=int(accept.sum()), candidates=len(ids), q10=q10, d95=d95))
    return pool_x[chosen], pool_y[chosen], chosen, stats


def schedule(y, sy, steps, batch, seed, weights=None):
    nclass = int(y.max()+1)
    count = np.bincount(y, minlength=nclass)+np.bincount(sy, minlength=nclass)
    rng = np.random.default_rng(seed)
    ix_class = rng.choice(nclass, size=steps*batch, p=count/count.sum())
    out = np.empty(len(ix_class), dtype=np.int32)
    exposures = []
    for c in range(nclass):
        pos = np.flatnonzero(ix_class == c)
        pos = rng.permutation(pos)
        real, synthetic = np.flatnonzero(y == c), np.flatnonzero(sy == c)+len(y)
        nr = (len(pos)+1)//2 if len(synthetic) else len(pos)
        # Separate streams for indices and positions keep sources paired across arms.
        arm_rng = np.random.default_rng(seed+1009*(c+1))
        if weights is None:
            probs = np.repeat(1.0/len(real), len(real))
        else:
            probs = weights[real].astype(float)
            probs /= probs.sum()
        out[pos[:nr]] = arm_rng.choice(real, size=nr, p=probs)
        if len(pos)>nr:
            out[pos[nr:]] = arm_rng.choice(synthetic, size=len(pos)-nr)
        exposures.append([int(c),nr,len(pos)-nr])
    return out.reshape(steps,batch),exposures


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--pool',required=True,help='Unscreened ordinary pool or preselected feedback pool with --selected.')
    p.add_argument('--verifier',required=True)
    p.add_argument('--selected',action='store_true')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--steps',type=int,default=100000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=6612)
    p.add_argument('--select-seed',type=int,default=620612)
    p.add_argument('--weights',help='NPZ with one positive replay weight per real training row under weights')
    p.add_argument('--shuffle-weights',action='store_true')
    p.add_argument('--compile',action='store_true')
    a=p.parse_args()
    if a.shuffle_weights and not a.weights: raise ValueError('shuffling requires replay weights')
    a.out.mkdir(exist_ok=True, parents=True)
    config=dict(steps=a.steps, batch=a.batch, seed=a.seed,select_seed=a.select_seed, target_per_class=500,
                selected=a.selected, shuffle_weights=a.shuffle_weights,
                data_sha=digest(a.data), pool_sha=digest(a.pool),verifier_sha=digest(a.verifier),
                weights_sha=digest(a.weights) if a.weights else None, split_seed=620612, recipe=1)
    manifest=a.out/'protocol.json'
    if manifest.exists() and load_json(str(manifest))!=config: raise ValueError('different recipe at existing output')
    save_json(config,str(manifest))
    if (a.out/'complete.json').exists() and (a.out/'gen'/'ema.pt').is_file(): return
    with np.load(a.data, allow_pickle=False) as d:
        x,y=d['train_x'],d['train_y'].reshape(-1)
        all_vy=d['val_y'].reshape(-1); keep=tune_ids(all_vy)
        vx,vy=d['val_x'][keep],all_vy[keep]
    counts = np.bincount(y)
    target = np.maximum(0,500-counts)
    extra=a.out/'extras.npz'
    if not extra.exists():
        if a.selected:
            with np.load(a.pool,allow_pickle=False) as pool: sx,sy=pool['images'],pool['labels'].reshape(-1)
            if not np.array_equal(np.bincount(sy,minlength=len(counts)),target): raise ValueError('incorrect feedback quotas')
            ids,stats=[],[]
        else:
            sx,sy,ids,stats=feedback(x,y,vx,vy,a,target)
        save_json(dict(counts=counts.tolist(), target=target.tolist(),stats=stats),str(a.out/'selection.json'))
        save_npz(str(extra),images=sx,labels=sy,indices=np.array(ids,dtype=np.int64))
    with np.load(extra,allow_pickle=False) as e: sx,sy=e['images'],e['labels']
    w=None
    if a.weights:
        with np.load(a.weights,allow_pickle=False) as arr: w=arr['weights'].copy()
        if w.shape!=y.shape or not np.isfinite(w).all() or (w<=0).any(): raise ValueError('invalid replay weights')
        if a.shuffle_weights:
            rng=np.random.default_rng(a.select_seed+91)
            for c in np.unique(y):
                ix=np.flatnonzero(y==c); w[ix]=rng.permutation(w[ix])
    indices, exposure=schedule(y,sy,a.steps,a.batch,a.seed,w)
    save_json(dict(class_real_synthetic=exposure, schedule_sha256=hashlib.sha256(indices.tobytes()).hexdigest()),str(a.out/'exposures.json'))
    cfg=dict(n_classes=len(counts), steps=a.steps, batch_size=a.batch, seed=a.seed,
             ckpt_every=2000, log_every=500, compile=a.compile, checkpoint_rng=True)
    diffusion.train(to_float(np.concatenate([x,sx])),torch.from_numpy(np.concatenate([y,sy])).long(),
                    str(a.out/'gen'),cfg,batch_indices=indices)
    save_json(dict(steps=a.steps, ema_sha256=digest(a.out/'gen'/'ema.pt')),str(a.out/'complete.json'))


if __name__=='__main__':
    main()
