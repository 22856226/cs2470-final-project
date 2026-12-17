"""Read-only CPU verification of a completed two-domain December 7 archive."""
import argparse
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import dec7_comparison_trial as trial
from dec6_dynamics import sha_file
from dec6_final_trial import need, read
from medsyn import classifier, metrics
from medsyn.utility_proxy import array_hash


def check_values(actual, expected, where, atol=1e-10):
    """Cross-check full vectors and nested keyed reports without NumPy broadcasting."""
    if isinstance(expected, dict):
        need(isinstance(actual, dict) and set(actual) == set(expected), f'fields differ: {where}')
        for key, value in expected.items():
            check_values(actual[key], value, f'{where}/{key}', atol)
        return
    a, e = np.asarray(actual), np.asarray(expected)
    need(a.shape == e.shape and np.isfinite(a).all() and np.isfinite(e).all() and
         np.allclose(a, e, atol=atol, rtol=0), f'values differ: {where}')


def verify_protocol(root):
    protocol = root / 'trial_protocol.json'
    p = read(protocol)
    required = dict(domains=list(trial.DOMAINS), arms=list(trial.ARMS), seeds=list(trial.SEEDS),
                    baseline=trial.BASELINE, target_per_class=500, train_counts=trial.TRAIN_COUNTS,
                    train_array_hashes={d:list(h) for d,h in trial.TRAIN.items()},
                    official_test_identities={d:list(h) for d,h in trial.TEST.items()},
                    comparison_scope=trial.COMPARISON_SCOPE, recipe=classifier.DEFAULTS,
                    primary='mean(balanced_acc, mean(f1 of three least frequent training classes))',
                    design='one pool per domain and arm shared over three independently trained classifier seeds',
                    evaluation='existing official cohorts, all arms scored, no selection on these scores',
                    classifier_sha256=sha_file(Path(classifier.__file__)),
                    metrics_sha256=sha_file(Path(metrics.__file__)), driver_sha256=sha_file(Path(trial.__file__)))
    need(p == required, 'frozen protocol differs from the verification copy of the trial/data/code')
    return sha_file(protocol)


def verify_inventory(root, keys):
    # Confirm completion before even opening a local dataset or prediction archive.
    summary = read(root/'summary.json')
    need(set((root/'fits').glob('*/*/*/classifier.pt')) ==
         {root/'fits'/k/'classifier.pt' for k in keys}, 'weight inventory differs')
    need(set((root/'fits').glob('*/*/*/fit.json')) ==
         {root/'fits'/k/'fit.json' for k in keys}, 'fit receipt inventory differs')
    for name in ('outcome.json', 'predictions.npz'):
        need(set((root/'scores').glob('*/*/*/'+name)) ==
             {root/'scores'/k/name for k in keys}, f'official score archive incomplete: {name}')
    return summary


def verify_pool(root, domain, arm):
    path = root/'inputs'/domain/(arm+'.npz')
    _, _, digest = trial.load_pool(path, domain, arm)
    with np.load(path, allow_pickle=False) as pool:
        meta = json.loads(str(pool['metadata']))
    signature = meta['signature']
    expected = dict(domain=domain, arm=arm, quotas=trial.quota(domain), ceiling=500,
                    train_x_sha256=trial.TRAIN[domain][0], train_y_sha256=trial.TRAIN[domain][1])
    need(all(signature[k] == value for k,value in expected.items()), f'input binding differs: {path}')
    receipt = read(path.with_suffix('.json'))
    need(receipt == dict(**signature, pool_sha256=digest, details=meta['details']),
         f'input receipt differs: {path}')
    return digest


def official_data(data_dir, domain):
    with np.load(data_dir/(domain+'.npz'), allow_pickle=False) as z:
        labels = z['test_y'].reshape(-1)
        need((len(labels), array_hash(z['test_x']), array_hash(labels)) == trial.TEST[domain],
             f'wrong official evaluation cases: {domain}')
        ids = {k[5:]:z[k] for k in ('test_image_id', 'test_lesion_id', 'test_patient_id') if k in z}
    if domain == trial.DOMAINS[1]:
        need(len(np.unique(ids['lesion_id'])) == 1149, 'Derma-C lesion set changed')
    return labels, ids


def recompute(logits, y, n_classes, tail):
    tensor = torch.from_numpy(logits)
    m = metrics.classification(tensor, y, n_classes)
    m['tail_recall'] = float(np.mean(np.asarray(m['recall'])[tail]))
    m['tail_f1'] = float(np.mean(np.asarray(m['f1'])[tail]))
    m['primary'] = float((m['balanced_acc']+m['tail_f1'])/2)
    m['confusion_matrix'] = np.bincount(y.astype(np.int64)*n_classes+logits.argmax(1),
                                         minlength=n_classes**2).reshape(n_classes,n_classes).tolist()
    return m


def verify_cell(root, protocol, seal, domain, arm, seed, pool_sha, labels, case_ids):
    key = trial.cell_name(domain, arm, seed)
    folder = root/'fits'/key
    weight = folder/'classifier.pt'
    fit = read(folder/'fit.json')
    ident = trial.identity(protocol, domain, arm, seed, pool_sha)
    need(fit == seal[key] and fit == dict(identity=ident, weight_sha256=sha_file(weight)), f'fit differs: {key}')
    state = torch.load(weight, map_location='cpu', weights_only=True)
    need(state['identity'] == ident and len(state['model']) > 0, f'in-weight identity differs: {key}')
    scores = root/'scores'/key
    row = read(scores/'outcome.json')
    path = scores/'predictions.npz'
    n_classes = len(trial.TRAIN_COUNTS[domain])
    tail = np.argsort(trial.TRAIN_COUNTS[domain], kind='stable')[:3]
    expected_counts = np.bincount(labels.astype(np.int64), minlength=n_classes).tolist()
    need(row['fit'] == fit and row['predictions_sha256'] == sha_file(path) and
         row['test_sha256'] == list(trial.TEST[domain][1:]) and row['n'] == len(labels) and
         row['test_counts'] == expected_counts and row['tail_classes'] == tail.tolist(),
         f'score provenance differs: {key}')
    with np.load(path, allow_pickle=False) as pred:
        need(set(pred.files) == {'index','logits','labels',*case_ids} and
             np.array_equal(pred['index'], np.arange(len(labels))) and np.array_equal(pred['labels'], labels)
             and all(np.array_equal(pred[k],v) for k,v in case_ids.items()), f'prediction rows differ: {key}')
        logits = pred['logits']
    need(logits.shape == (len(labels),n_classes) and logits.dtype.kind == 'f' and np.isfinite(logits).all(),
         f'invalid logits: {key}')
    calculated = recompute(logits, labels, n_classes, tail)
    need(set(calculated) == set(row['metrics']), f'metric fields differ: {key}')
    for metric, value in calculated.items():
        # CPU softmax rounding varies slightly across build/CPU architectures,
        # which can affect AUC ranks for nearly tied scores. Other metrics are exact counts.
        tol = 5e-6 if metric in ('auc','macro_auc') else 1e-10
        check_values(row['metrics'][metric], value, f'{key}/{metric}', tol)
    return calculated


def verify_means(table, measurements, where):
    for metric in trial.SCALARS:
        vals = [m[metric] for m in measurements.values()]
        tol = 1e-5 if metric == 'macro_auc' else 1e-10
        check_values(table['mean'][metric], np.mean(vals), f'{where}/mean/{metric}', tol)
        check_values(table['seed_sd'][metric], np.std(vals,ddof=1), f'{where}/seed_sd/{metric}', tol)
    for metric in trial.CLASS_METRICS:
        expected = np.mean([m[metric] for m in measurements.values()], axis=0)
        check_values(table['mean_per_class'][metric], expected, f'{where}/class/{metric}',
                     5e-6 if metric == 'auc' else 1e-10)
    check_values(table['primary_by_seed'], {str(s):m['primary'] for s,m in measurements.items()},
                 f'{where}/primary_by_seed')


def verify(root, data_dir):
    keys = {trial.cell_name(d,a,s) for d,a,s in product(trial.DOMAINS,trial.ARMS,trial.SEEDS)}
    summary = verify_inventory(root, keys)
    protocol = verify_protocol(root)
    seal = trial.sealed(SimpleNamespace(root=root), protocol)
    need(summary['protocol_sha256'] == protocol and summary['seal_sha256'] == sha_file(root/'model_seal.json')
         and summary['n_fits'] == len(keys) and summary['comparison_scope'] == trial.COMPARISON_SCOPE and
         set(summary['domains']) == set(trial.DOMAINS), 'summary provenance differs')
    verified = {}
    for domain in trial.DOMAINS:
        observed = summary['domains'][domain]
        labels, ids = official_data(data_dir, domain)
        counts = trial.TRAIN_COUNTS[domain]
        need(observed['test_n'] == len(labels) and observed['test_counts'] == np.bincount(labels).tolist() and
             observed['tail_classes'] == np.argsort(counts,kind='stable')[:3].tolist() and
             observed['added_counts'] == trial.quota(domain) and set(observed['arms']) == set(trial.ARMS) and
             set(observed['paired_differences']) == set(trial.METHODS), f'domain aggregate differs: {domain}')
        all_cells = {}
        for arm in trial.ARMS:
            pool_sha = verify_pool(root,domain,arm)
            all_cells[arm] = {s:verify_cell(root, protocol, seal, domain, arm, s, pool_sha, labels, ids)
                              for s in trial.SEEDS}
            verify_means(observed['arms'][arm], all_cells[arm], f'{domain}/{arm}')
        differences = {}
        for arm in trial.METHODS:
            contrasts = observed['paired_differences'][arm]
            need(set(contrasts) == {trial.BASELINE} and set(contrasts[trial.BASELINE]) == set(trial.SCALARS),
                 f'unexpected contrasts: {domain}/{arm}')
            for name in trial.SCALARS:
                value = trial.paired_delta(all_cells[arm], all_cells[trial.BASELINE], name)
                check_values(contrasts[trial.BASELINE][name], value, f'{domain}/{arm}/delta/{name}',
                             2e-3 if name == 'macro_auc' else 1e-8)
            differences[arm] = contrasts[trial.BASELINE]['primary']
        verified[domain] = dict(n_test=len(labels), n_pools=len(trial.ARMS),
                                n_classifiers=len(trial.ARMS)*len(trial.SEEDS), paired_primary_pp=differences)
    return dict(verified=True, protocol_sha256=protocol, n_verified_weights=len(keys),
                n_verified_pools=len(trial.ARMS)*len(trial.DOMAINS), summary_sha256=sha_file(root/'summary.json'),
                metrics_from_saved_logits=True, domains=verified)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/research_dec7'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    print(json.dumps(verify(args.root,args.data_dir), indent=2, ensure_ascii=False))
