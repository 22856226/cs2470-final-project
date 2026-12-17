"""Fixed-budget Path and Derma-C comparison on official, previously studied cohorts.

Each cell fits on train_x, train_y and an already prepared class-matched pool.
The first read of test arrays is gated by the seal of all 36 fitted weights.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsyn import classifier, metrics
from medsyn.utility_proxy import array_hash
from medsyn.utils import get_device, log, save_json, save_npz, save_torch, to_float
from dec6_dynamics import sha_file, sha_stream
from dec6_final_trial import TRAIN, guard, immutable, need, read, train_arrays


DOMAINS = ('pathmnist_lt100', 'dermamnist_c')
SEEDS = (41, 42, 43)
BASELINE = 'ordinary_random'
METHODS = ('drop_hard', 'i1_0.8', 'head_0.9', 'coverage_0.4', 'targeted_g3')
ARMS = (BASELINE, *METHODS)
COMPARISON_SCOPE = ('Whole recipes versus the same ordinary random-pool control at the same class quotas. '
                    'These contrasts do not isolate cross-class origin, coverage targeting or selective replay.')
SCALARS = ('primary', 'balanced_acc', 'macro_f1', 'tail_f1', 'tail_recall', 'acc', 'macro_auc')
CLASS_METRICS = ('precision', 'recall', 'f1', 'auc')
TRAIN_COUNTS = {
    DOMAINS[0]: [5000, 2811, 1581, 889, 500, 281, 158, 88, 50],
    DOMAINS[1]: [273, 448, 944, 102, 1021, 5309, 118],
}
# Array identities from the previous final-outcomes archive, not fitted from the test set.
TEST = {
    DOMAINS[0]: (7180, '07590fc4d9f0a20dcb2b6bb1b4fac2b3de6b8665a0e802ea49ae0293f830f084',
                 '46c67707682b22f17b6a4acbb307a510e9626ae005262b2c5938a46b0c3c8fe3'),
    DOMAINS[1]: (1227, 'b4ee984fff2cfa594dbadf2d9e8f2afffb70ade6d4e6295a59ba82eaabc33ef6',
                 '1f22d775bd5e81a5fe7c35de7d77f08c918e02dd8a9593c557b03ed2da73020c'),
}


def freeze_protocol(root):
    """Safe to call concurrently with materialization of the remaining pools."""
    path = root / 'trial_protocol.json'
    contract = dict(domains=list(DOMAINS), arms=list(ARMS), seeds=list(SEEDS), comparison_scope=COMPARISON_SCOPE,
                    baseline=BASELINE, target_per_class=500, train_counts=TRAIN_COUNTS,
                    train_array_hashes={k: list(v) for k, v in TRAIN.items()},
                    official_test_identities={k: list(v) for k, v in TEST.items()},
                    primary='mean(balanced_acc, mean(f1 of three least frequent training classes))',
                    design='one pool per domain and arm shared over three independently trained classifier seeds',
                    evaluation='existing official cohorts, all arms scored, no selection on these scores',
                    recipe=classifier.DEFAULTS, classifier_sha256=sha_file(Path(classifier.__file__)),
                    metrics_sha256=sha_file(Path(metrics.__file__)), driver_sha256=sha_file(Path(__file__)))
    immutable(path, contract)
    return sha_file(path)


def cell_name(domain, arm, seed):
    return f'{domain}/{arm}/s{seed}'


def quota(domain):
    return np.maximum(500 - np.asarray(TRAIN_COUNTS[domain]), 0).tolist()


def load_pool(path, domain, arm):
    # Open once so the input hash describes exactly the same inode as the returned arrays.
    with path.open('rb') as src:
        digest = sha_stream(src)
        src.seek(0)
        with np.load(src, allow_pickle=False) as z:
            images, labels = z['images'], z['labels']
            if 'metadata' in z:
                metadata = json.loads(str(z['metadata']))
                signature = metadata.get('signature', metadata)
                for key, expected in [('arm', arm), ('domain', domain), ('quotas', quota(domain))]:
                    if key in signature:
                        need(signature[key] == expected, f'{path}: inconsistent {key}')
    need(labels.shape in ((len(images),), (len(images), 1)) and labels.dtype.kind in 'iu'
         and images.dtype == np.uint8 and images.shape == (len(labels), 32, 32, 3), f'{path}: invalid arrays')
    labels = labels.reshape(-1).astype(np.int64, copy=False)
    counts = TRAIN_COUNTS[domain]
    need(np.all((labels >= 0) & (labels < len(counts)))
         and np.bincount(labels, minlength=len(counts)).tolist() == quota(domain), f'{path}: incorrect class quotas')
    return images, labels, digest


def identity(protocol, domain, arm, seed, pool_hash):
    return dict(protocol_sha256=protocol, domain=domain, arm=arm, seed=seed, pool_sha256=pool_hash,
                added_counts=quota(domain), cfg=dict(classifier.DEFAULTS, seed=seed))


def fit(args, protocol):
    domain, arm, seed = args.domain, args.arm, args.seed
    folder = args.root / 'fits' / cell_name(domain, arm, seed)
    weights, record = folder / 'classifier.pt', folder / 'fit.json'
    with guard(weights):
        x, y, train = train_arrays(args.data_dir / f'{domain}.npz')
        need((train['train_x'], train['train_y']) == TRAIN[domain]
             and train['counts'] == TRAIN_COUNTS[domain], f'{domain}: wrong training arrays')
        pool = args.root / 'inputs' / domain / f'{arm}.npz'
        synth, targets, pool_hash = load_pool(pool, domain, arm)
        info = identity(protocol, domain, arm, seed, pool_hash)
        if record.exists():
            previous = read(record)
            need(previous['identity'] == info and previous['weight_sha256'] == sha_file(weights),
                 f'completed fit differs: {folder}')
            return
        if weights.exists():
            state = torch.load(weights, map_location='cpu', weights_only=True)
            need(state['identity'] == info, f'incomplete fit has incompatible weights: {folder}')
        else:
            need(not (args.root / 'model_seal.json').exists(), 'sealed weight set cannot accept new fits')
            model = classifier.train(to_float(x), torch.from_numpy(y), len(train['counts']),
                                     to_float(synth), torch.from_numpy(targets), cfg=info['cfg'])
            save_torch(dict(identity=info, model=model.state_dict()), str(weights))
        save_json(dict(identity=info, weight_sha256=sha_file(weights)), str(record))
    log(f'Fit {folder}')


def seal(args, protocol):
    cells = {}
    for domain, arm in product(DOMAINS, ARMS):
        pool_hash = sha_file(args.root / 'inputs' / domain / f'{arm}.npz')
        for seed in SEEDS:
            key = cell_name(domain, arm, seed)
            folder = args.root / 'fits' / key
            record = read(folder / 'fit.json')
            need(record['identity'] == identity(protocol, domain, arm, seed, pool_hash)
                 and record['weight_sha256'] == sha_file(folder / 'classifier.pt'), f'fit mismatch: {key}')
            cells[key] = record
    immutable(args.root / 'model_seal.json', dict(protocol_sha256=protocol, cells=cells))
    log(f'Sealed {len(cells)} fitted classifiers')


def sealed(args, protocol):
    sealed_models = read(args.root / 'model_seal.json')
    expected = {cell_name(*c) for c in product(DOMAINS, ARMS, SEEDS)}
    need(sealed_models['protocol_sha256'] == protocol and set(sealed_models['cells']) == expected,
         'missing or mismatched final model seal')
    return sealed_models['cells']


def score_one(args, cells, domain, arm, seed):
    key = cell_name(domain, arm, seed)
    fitted = cells[key]
    weights = args.root / 'fits' / key / 'classifier.pt'
    folder = args.root / 'scores' / key
    record, predictions = folder / 'outcome.json', folder / 'predictions.npz'
    with guard(record):
        need(sha_file(weights) == fitted['weight_sha256'], f'model changed after seal: {key}')
        if record.exists():
            complete = read(record)
            need(complete['fit'] == fitted and complete['predictions_sha256'] == sha_file(predictions),
                 f'completed score differs: {key}')
            return
        with np.load(args.data_dir / f'{domain}.npz', allow_pickle=False) as z:
            x, y = z['test_x'], z['test_y'].reshape(-1)
            ids = {k[5:]: z[k] for k in ('test_image_id', 'test_lesion_id', 'test_patient_id') if k in z}
        need((len(y), array_hash(x), array_hash(y)) == TEST[domain], f'{domain}: official cases changed')
        counts = TRAIN_COUNTS[domain]
        n_classes = len(counts)
        need(set(np.unique(y)) == set(range(n_classes)) and
             all(len(v) == len(y) for v in ids.values()), 'incorrect class or sample identifiers')
        if domain == DOMAINS[1]:
            need('lesion_id' in ids and len(np.unique(ids['lesion_id'])) == 1149, 'incorrect official skin lesion set')
        state = torch.load(weights, map_location='cpu', weights_only=True)
        need(state['identity'] == fitted['identity'], f'wrong in-file identity: {key}')
        model = classifier.build(n_classes)
        model.load_state_dict(state['model'])
        model.to(get_device()).eval()
        logits = classifier.predict(model, to_float(x), batch_size=512)
        need(torch.isfinite(logits).all(), 'nonfinite predictions')
        m = metrics.classification(logits, y, n_classes)
        tail = np.argsort(counts, kind='stable')[:3]
        for metric in ('recall', 'f1'):
            m['tail_' + metric] = float(np.mean(np.asarray(m[metric])[tail]))
        m['primary'] = (m['balanced_acc'] + m['tail_f1']) / 2
        pred = logits.argmax(1).numpy()
        m['confusion_matrix'] = np.bincount(y.astype(np.int64) * n_classes + pred,
                                             minlength=n_classes ** 2).reshape(n_classes, n_classes).tolist()
        save_npz(str(predictions), index=np.arange(len(y)), logits=logits.numpy(), labels=y, **ids)
        save_json(dict(fit=fitted, test_sha256=list(TEST[domain][1:]), n=len(y), tail_classes=tail.tolist(),
                       test_counts=np.bincount(y, minlength=n_classes).tolist(), metrics=m,
                       predictions_sha256=sha_file(predictions)), str(record))
    log(f'{key}: primary={m["primary"]:.6f}')


def paired_delta(left, right, metric):
    diff = np.asarray([left[s][metric] - right[s][metric] for s in SEEDS]) * 100
    return dict(mean_pp=float(diff.mean()), seed_sd_pp=float(diff.std(ddof=1)),
                by_seed_pp=dict(zip(map(str, SEEDS), diff.tolist())))


def summarize(args, protocol):
    cells = sealed(args, protocol)
    domains = {}
    for domain in DOMAINS:
        by_arm, tables = {}, {}
        for arm in ARMS:
            measurements = {}
            for seed in SEEDS:
                key = cell_name(domain, arm, seed)
                folder = args.root / 'scores' / key
                row = read(folder / 'outcome.json')
                need(row['fit'] == cells[key] and row['test_sha256'] == list(TEST[domain][1:])
                     and row['n'] == TEST[domain][0]
                     and row['predictions_sha256'] == sha_file(folder / 'predictions.npz'), f'inconsistent score: {key}')
                measurements[seed] = row['metrics']
            by_arm[arm] = measurements
            tables[arm] = dict(mean={k: float(np.mean([m[k] for m in measurements.values()])) for k in SCALARS},
                               seed_sd={k: float(np.std([m[k] for m in measurements.values()], ddof=1)) for k in SCALARS},
                               mean_per_class={k: np.mean([m[k] for m in measurements.values()], axis=0).tolist()
                                               for k in CLASS_METRICS},
                               primary_by_seed={str(s): measurements[s]['primary'] for s in SEEDS})
        comparisons = {}
        for arm in METHODS:
            comparisons[arm] = {BASELINE: {k: paired_delta(by_arm[arm], by_arm[BASELINE], k) for k in SCALARS}}
        domains[domain] = dict(test_n=TEST[domain][0], test_counts=row['test_counts'], tail_classes=row['tail_classes'],
                               added_counts=quota(domain), arms=tables, paired_differences=comparisons)
    immutable(args.root / 'summary.json', dict(protocol_sha256=protocol, seal_sha256=sha_file(args.root / 'model_seal.json'),
              domains=domains, n_fits=len(cells), comparison_scope=COMPARISON_SCOPE, uncertainty='SD across three paired classifier seeds, one generator '
              'lineage per domain. Does not quantify sampling variation across patients, sites or training pools.'))
    log(f'Wrote {args.root / "summary.json"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('protocol', 'fit', 'seal', 'score', 'summarize'):
        p = sub.add_parser(action)
        p.add_argument('--root', '--out-dir', type=Path, default=Path('runs/research_dec7'))
        p.add_argument('--data-dir', type=Path, default=Path('data'))
        if action in ('fit', 'score'):
            p.add_argument('--domain', choices=DOMAINS, required=action == 'fit')
            p.add_argument('--arm', choices=ARMS, required=action == 'fit')
            p.add_argument('--seed', type=int, choices=SEEDS, required=action == 'fit')
    args = parser.parse_args()
    protocol = freeze_protocol(args.root)
    if args.action == 'score':
        cells = sealed(args, protocol)
        for domain, arm, seed in product((args.domain,) if args.domain else DOMAINS,
                                         (args.arm,) if args.arm else ARMS, (args.seed,) if args.seed else SEEDS):
            score_one(args, cells, domain, arm, seed)
    elif args.action != 'protocol':
        {'fit': fit, 'seal': seal, 'summarize': summarize}[args.action](args, protocol)


if __name__ == '__main__':
    main()
