"""Probe, select, and independently refit PathMNIST synthetic augmentation conditions."""
import argparse
import fcntl
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsyn import allocate, classifier
from medsyn.utility_proxy import array_hash
from medsyn.utils import get_device, log, save_npz, save_torch, seed_all, to_float


CANDIDATE_SEED = 620601
MASK_SEED = 620602
STEPS = tuple(range(300, 3001, 300))
RULES = ('random', 'conf', 'entropy', 'drop_hard', 'ambiguous', 'aum', 'drop_hard_declining')


def check(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def sha_file(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else sha_stream(handle)


def sha_stream(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(4 << 20), b''):
        digest.update(block)
    return digest.hexdigest()


def read_xy(path, xkey, ykey):
    with np.load(path, allow_pickle=False) as data:
        x, y = data[xkey], data[ykey].reshape(-1)
    check(x.shape == (len(y), 32, 32, 3) and x.dtype == np.uint8 and y.dtype.kind in 'iu',
          f'{path}: expected uint8 NHWC 32x32 image / integer label arrays')
    return x, y.astype(np.int64, copy=False)


def prepare(args):
    real, y = read_xy(args.data, 'train_x', 'train_y')
    counts = np.bincount(y)
    check(len(counts) >= 2 and np.all(counts > 0), 'training classes must be contiguous from zero')
    ceiling = getattr(args, 'quota_ceiling', None)
    quotas = (allocate.allocate(counts, 2 * len(y), 'topup') if ceiling is None
              else np.maximum(0, int(ceiling) - counts))
    shared = args.out_dir / 'candidates.npz'
    signature = dict(format=1, candidate_seed=CANDIDATE_SEED, train_x=array_hash(real), train_y=array_hash(y),
                     pool_sha256=sha_file(args.pool), real_counts=counts.tolist(), quotas=quotas.tolist())
    with exclusive(shared.with_suffix('.lock')):
        if not shared.is_file():
            pool, labels = read_xy(args.pool, 'images', 'labels')
            check(np.all((0 <= labels) & (labels < len(counts))), 'pool label outside training classes')
            rng = np.random.default_rng(CANDIDATE_SEED)
            pieces = []
            for c, n in enumerate(quotas):
                available = np.flatnonzero(labels == c)
                check(len(available) >= 3 * n, f'class {c} has {len(available)} images, needs {3*n}')
                pieces.append(rng.choice(available, size=3 * n, replace=False))
            ids = np.concatenate(pieces)
            save_npz(str(shared), images=pool[ids], labels=labels[ids], pool_ids=ids, metadata=json.dumps(signature))
            log(f'Fixed {len(ids)} synthetic candidates and quotas {quotas.tolist()}')
        with np.load(shared, allow_pickle=False) as z:
            check(json.loads(str(z['metadata'])) == signature, 'conflicting candidate cache or changed training inputs')
            synth, sy, ids = z['images'], z['labels'], z['pool_ids']
        check(np.array_equal(np.bincount(sy, minlength=len(quotas)), 3*quotas) and
              len(np.unique(ids)) == len(ids) and len(sy) == len(ids) == len(synth), 'invalid candidate allocation')
    return real, y, synth, sy, ids, signature


def artificial_labels(labels, k, run, seed):
    marked = np.zeros(len(labels), dtype=bool)
    if run != 'none':
        rng = np.random.default_rng(np.random.SeedSequence([MASK_SEED,seed]))
        for c in range(k):
            shuffled = rng.permutation(np.flatnonzero(labels == c))
            n = len(shuffled) // (k+1)
            start = 0 if run == 'A' else n
            marked[shuffled[start:start+n]] = True
        check(marked.any(), 'not enough synthetic candidates for an artificial class')
    synthetic_targets = labels.copy()
    synthetic_targets[marked] = k
    return marked, synthetic_targets


def probe_path(args, variant):
    return args.out_dir / f'probe_s{args.seed}_{variant}.npz'


def run_probe(args):
    real, yr, synth, ys, ids, signature = prepare(args)
    variant, k = args.threshold_set, len(signature['quotas'])
    marked, training_y = artificial_labels(ys, k, variant, args.seed)
    out = probe_path(args, variant)
    cfg = dict(classifier.DEFAULTS, seed=args.seed)
    record_steps = STEPS
    device = get_device()
    if args.smoke:
        cfg.update(steps=12, batch_size=4)
        record_steps = tuple(range(1,11))
        device = torch.device('cpu')
        torch.set_num_threads(1)
    signature = dict(signature, protocol='dynamics-2026-12-06-v1', seed=args.seed, threshold_set=variant,
                     cfg=cfg, record_steps=list(record_steps), mask_seed=MASK_SEED,
                     pool_id_sha256=array_hash(ids), candidate_x_sha256=array_hash(synth),
                     classifier_sha256=sha_file(Path(classifier.__file__)), smoke=args.smoke)
    with exclusive(out.with_suffix('.lock')):
        if out.is_file():
            with np.load(out, allow_pickle=False) as z:
                check(json.loads(str(z['metadata'])) == signature and int(z['trained_steps']) == cfg['steps'],
                      f'conflicting completed probe: {out}')
            return
        seed_all(args.seed)
        x = to_float(np.concatenate([real, synth])).to(device)
        y = torch.from_numpy(np.concatenate([yr,training_y])).to(device)
        del real, synth
        model = classifier.build(k + int(variant != 'none')).to(device)
        if device.type == 'cuda':
            model = model.to(memory_format=torch.channels_last)
            torch.backends.cudnn.benchmark = True
        opt = torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=.9, nesterov=True, weight_decay=cfg['weight_decay'])
        resume = out.with_suffix('.resume.pt')
        snapshots, completed = [], 0
        if resume.is_file():
            state = torch.load(resume, map_location='cpu', weights_only=False)
            check(state['metadata'] == signature and state['device'] == device.type, 'incompatible probe resume state')
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['cpu_rng'])
            if device.type == 'cuda':
                torch.cuda.set_rng_state(state['device_rng'],device)
            if device.type == 'mps':
                torch.mps.set_rng_state(state['device_rng'])
            completed = state['step']
            snapshots = list(state['logits'].numpy())
            check(len(snapshots) == sum(step <= completed for step in record_steps), 'missing snapshot in resume')
            del state
            log(f'Resuming {out.name} at step {completed}')
        model.train()
        warm, total = cfg['warmup'], cfg['steps']
        for step in range(completed, total):
            lr = cfg['lr']*((step+1)/warm if step < warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm))))
            for group in opt.param_groups:
                group['lr'] = lr
            idx = torch.randint(len(y), (cfg['batch_size'],), device=device)
            batch = classifier._augment(x[idx])
            with classifier._autocast(device):
                logits = model(batch)
            # Identical plain classifier objective. Every real and synthetic example has weight 1.
            loss = torch.nn.functional.cross_entropy(logits.float(), y[idx], reduction='none').sum()/len(idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            completed = step+1
            if completed in record_steps:
                model.eval()
                scores = classifier.predict(model, x[len(yr):], batch_size=args.eval_batch).numpy().astype(np.float16)
                check(np.isfinite(scores).all(), 'nonfinite logits after float16 conversion')
                snapshots.append(scores)
                model.train()
                log(f'{out.name}: recorded {completed}/{total} ({len(scores)} candidates)')
            if completed < total and (completed in record_steps or completed % 600 == 0):
                device_rng = None
                if device.type == 'cuda':
                    device_rng = torch.cuda.get_rng_state(device)
                if device.type == 'mps':
                    device_rng = torch.mps.get_rng_state()
                save_torch(dict(metadata=signature, step=completed, model=model.state_dict(), optimizer=opt.state_dict(),
                                cpu_rng=torch.get_rng_state(), device_rng=device_rng, device=device.type,
                                logits=torch.from_numpy(np.stack(snapshots))), str(resume))
        save_npz(str(out), metadata=json.dumps(signature), pool_ids=ids, labels=ys, artificial=marked,
                 logits=np.stack(snapshots), steps=record_steps, trained_steps=completed)
        resume.unlink(missing_ok=True)
        log(f'Completed {out.name} at {completed} optimizer steps')


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare','probe','select','train','evaluate','mechanism'):
        p = subs.add_parser(name)
        p.add_argument('--data', type=Path, required=True)
        p.add_argument('--pool', type=Path, required=True, help='full generated pool, before candidate sampling')
        p.add_argument('--out-dir', type=Path, required=True, help='distinct per generator and pool')
        p.add_argument('--seed', type=int, default=0, help='paired classifier and probe seed')
        p.add_argument('--smoke', action='store_true', help='12 CPU updates for a compact synthetic fixture')
        if name == 'probe':
            p.add_argument('--threshold-set', choices=('none','A','B'), default='none')
            p.add_argument('--eval-batch', type=int, default=512)
        if name in ('select','train','evaluate'):
            p.add_argument('--rule', choices=RULES, required=True)
        if name == 'select':
            p.add_argument('--verifier', type=Path, help='frozen real-only plain classifier weights for conf / entropy')
        if name in ('train','evaluate'):
            p.add_argument('--mode', choices=('plain','logit_adjust'), default='plain')
        if name == 'train':
            p.add_argument('--fit-only', action='store_true', help='write classifier and identity, without opening validation or test')
        if name == 'evaluate':
            p.add_argument('--nomination', type=Path, required=True, help='locked JSON specifying exact nominated rules')
            p.add_argument('--split', choices=('lock','test'), required=True)
        if name == 'mechanism':
            p.add_argument('--oracle', type=Path, required=True)
    args = parser.parse_args()
    check(args.seed >= 0, 'seed must be nonnegative')
    if args.command == 'probe':
        check(args.eval_batch > 0, 'eval batch must be positive')
        run_probe(args)
    elif args.command == 'prepare':
        prepare(args)
    else:
        import dec6_dynamics_rules
        getattr(dec6_dynamics_rules, args.command)(args)


if __name__ == '__main__':
    cli()
