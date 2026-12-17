"""Paired full-dose MedSyn trial. Official test arrays are read after all 36 fits are sealed."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

import dec7_comparison_trial as previous
import dec7_verify_archive as audit
from dec6_dynamics import sha_file, sha_stream
from dec6_final_trial import TRAIN, guard, immutable, need, read, train_arrays
from dec7_comparison_trial import (
    ARMS, BASELINE, CLASS_METRICS, DOMAINS, METHODS, SCALARS, SEEDS, TEST,
    TRAIN_COUNTS, cell_name, paired_delta, score_one, sealed,
)
from medsyn import classifier, metrics
from medsyn.utils import log, save_json, save_npz, save_torch, to_float

ROOT = Path('runs/research_dec8_full')
BUDGETS = {DOMAINS[0]: 20_000, DOMAINS[1]: 15_000}
# Water-fill from original class counts, with the integer ties frozen for portability.
QUOTAS = {
    DOMAINS[0]: (0, 484, 1714, 2406, 2795, 3014, 3137, 3206, 3244),
    DOMAINS[1]: (2711, 2536, 2041, 2882, 1964, 0, 2866),
}
SCOPE = 'Five complete augmentation recipes against ordinary_random at identical per-class quotas.'
UNCERTAINTY = ('SD across three paired blocks varying candidate sampling and classifier seed, '
               'conditional on frozen generator weights and these two previously studied test cohorts.')
SCRIPTS = Path(__file__).resolve().parent


def quota(domain):
    return list(QUOTAS[domain])


def block_seed(seed):
    need(seed in SEEDS, f'unregistered replicate {seed}')
    return seed


def pool_path(root, domain, arm, seed):
    return root / 'inputs' / domain / f's{seed}' / f'{arm}.npz'


def protocol_fields():
    files = [Path(__file__), Path(previous.__file__), Path(classifier.__file__), Path(metrics.__file__),
             *(SCRIPTS/name for name in ('dec8_full_inputs.py', 'dec6_anchors.py', 'dec6_dynamics.py',
                                         'dec6_dynamics_rules.py', 'dec6_final_trial.py'))]
    return dict(
        study='dec8_full_paired', domains=list(DOMAINS), arms=list(ARMS), baseline=BASELINE,
        seeds=list(SEEDS), block_seeds={str(s):block_seed(s) for s in SEEDS},
        budgets=BUDGETS, quotas={d:quota(d) for d in DOMAINS}, candidates_per_final_image=3,
        train_counts=TRAIN_COUNTS, train_array_hashes={d:list(h) for d,h in TRAIN.items()},
        official_test_identities={d:list(h) for d,h in TEST.items()}, classifier_recipe=classifier.DEFAULTS,
        primary='(balanced_acc + mean F1 of three least frequent training classes) / 2',
        design='Each domain, recipe and block has a separate prepared pool. The six arms share the classifier seed within each block.',
        preparation='Frozen DDPMs and verifier. Sample or generate three candidates per final quota. The ordinary reserve for gated methods is accounted separately in their receipts.',
        streams=dict(candidate='620601/block/class', final='620603/block/class', anchor='block/class/4',
                     noise='block/class/1', ordinary_fallback='block/class/6'),
        targeted_g3='Use existing targeted-replay G3 pools; their original recursive feedback used a per-class target of 500.',
        evaluation='Seal all 36 final model weights, then score every arm on the two previously used official cohorts.',
        comparison_scope=SCOPE, uncertainty=UNCERTAINTY,
        code_sha256={p.name:sha_file(p) for p in files},
    )


def freeze_protocol(root):
    path = root/'trial_protocol.json'
    immutable(path, protocol_fields())
    return sha_file(path)


def load_pool(root, domain, arm, seed):
    path = pool_path(root, domain, arm, seed)
    receipt = read(path.with_suffix('.json'))
    with path.open('rb') as src:
        digest = sha_stream(src)
        need(receipt['pool_sha256'] == digest, f'pool digest differs: {path}')
        src.seek(0)
        with np.load(src, allow_pickle=False) as z:
            images, labels = z['images'], z['labels']
            metadata = json.loads(str(z['metadata']))
    required = dict(domain=domain, arm=arm, seed=seed, quotas=quota(domain),
                    train_x_sha256=TRAIN[domain][0], train_y_sha256=TRAIN[domain][1])
    signature = metadata['signature']
    need(all(signature.get(k) == v for k,v in required.items()), f'incorrect pool binding: {path}')
    receipt_signature = receipt.get('signature', receipt)
    need(all(receipt_signature.get(k) == v for k,v in signature.items()), f'pool signature changed: {path}')
    stats = metadata['class_stats']
    need(receipt['class_stats'] == stats, f'pool source statistics changed: {path}')
    q = quota(domain)
    need(images.dtype == np.uint8 and images.shape == (sum(q),32,32,3)
         and labels.dtype.kind in 'iu' and labels.shape in ((sum(q),), (sum(q),1)), f'invalid tensors: {path}')
    labels = labels.reshape(-1).astype(np.int64, copy=False)
    need(np.all((labels >= 0) & (labels < len(q))) and
         np.bincount(labels, minlength=len(q)).tolist() == q, f'wrong class quotas: {path}')
    for i,n in enumerate(q):
        if n:
            need(stats[str(i)]['selected_count'] == n, f'origin count differs: {path} class {i}')
    return images, labels, digest


def identity(protocol, domain, arm, seed, pool_hash):
    return dict(protocol_sha256=protocol, domain=domain, arm=arm, seed=seed, block_seed=block_seed(seed),
                pool_sha256=pool_hash, added_counts=quota(domain), cfg=dict(classifier.DEFAULTS,seed=seed))


def fit(args, protocol):
    d,a,s = args.domain,args.arm,args.seed
    name = cell_name(d,a,s)
    folder = args.root/'fits'/name
    weights, record = folder/'classifier.pt', folder/'fit.json'
    with guard(weights):
        x,y,train = train_arrays(args.data_dir/f'{d}.npz')
        need((train['train_x'],train['train_y']) == TRAIN[d] and train['counts'] == TRAIN_COUNTS[d],
             f'{d}: training data changed')
        images, labels, digest = load_pool(args.root,d,a,s)
        ident = identity(protocol,d,a,s,digest)
        if record.exists():
            need(read(record) == dict(identity=ident,weight_sha256=sha_file(weights)), f'completed fit changed: {name}')
            return
        need(not (args.root/'model_seal.json').exists(), f'study already sealed: {name}')
        if weights.exists():
            state = torch.load(weights,map_location='cpu',weights_only=True)
            need(state['identity'] == ident and state['model'], f'incomplete fit differs: {name}')
        else:
            model = classifier.train(to_float(x),torch.from_numpy(y),len(TRAIN_COUNTS[d]),
                                     to_float(images),torch.from_numpy(labels),cfg=ident['cfg'])
            save_torch(dict(identity=ident,model=model.state_dict()), str(weights))
        save_json(dict(identity=ident,weight_sha256=sha_file(weights)),str(record))
    log(f'Fit {name}')


def checked_fit(root, protocol, d, a, s, pool_hash):
    folder = root/'fits'/cell_name(d,a,s)
    record = read(folder/'fit.json')
    need(record == dict(identity=identity(protocol,d,a,s,pool_hash),
                        weight_sha256=sha_file(folder/'classifier.pt')), f'invalid fit: {folder}')
    return record


def seal(args, protocol):
    cells = {}
    for d,a,s in product(DOMAINS,ARMS,SEEDS):
        source = pool_path(args.root,d,a,s)
        pk = sha_file(source)
        need(pk == read(source.with_suffix('.json'))['pool_sha256'], f'pool changed: {source}')
        cells[cell_name(d,a,s)] = checked_fit(args.root,protocol,d,a,s,pk)
    immutable(args.root/'model_seal.json',dict(protocol_sha256=protocol,cells=cells))
    log(f'Sealed {len(cells)} classifiers')


def probability_metrics(prob, logits, y, tail):
    """Recompute official metrics using the exact FP32 ranking used at score time."""
    k = prob.shape[1]
    pred = prob.argmax(axis=1)
    table = np.bincount(y*k + pred, minlength=k*k).reshape(k,k)
    recall = np.diag(table) / np.maximum(table.sum(axis=1),1)
    precision = np.diag(table) / np.maximum(table.sum(axis=0),1)
    both = precision+recall
    f1 = np.divide(2*precision*recall,both,out=np.zeros_like(both),where=both>0)
    auc = np.array([metrics._auc_binary(prob[:,i],y==i) for i in range(k)])
    balanced, tail_f1 = float(recall.mean()), float(f1[tail].mean())
    return dict(acc=float(np.mean(pred==y)), balanced_acc=balanced, macro_f1=float(f1.mean()),
                macro_auc=float(auc.mean()), recall=recall.tolist(),precision=precision.tolist(),
                f1=f1.tolist(),auc=auc.tolist(), tail_f1=tail_f1,tail_recall=float(recall[tail].mean()),
                primary=(balanced+tail_f1)/2, confusion_matrix=np.bincount(
                    y*k+logits.argmax(axis=1),minlength=k*k).reshape(k,k).tolist())


def probability_witness(folder, predictions_hash, create=False):
    """Bind original ranking to saved logits across CPUs with different softmax rounding."""
    witness = folder/'score_probabilities.npz'
    receipt = folder/'score_probabilities.json'
    with guard(receipt):
        if create and not receipt.exists():
            with np.load(folder/'predictions.npz',allow_pickle=False) as z:
                logits, labels = z['logits'], z['labels']
            probs = torch.softmax(torch.from_numpy(logits).float(),dim=1).numpy()
            row = read(folder/'outcome.json')
            need(row['predictions_sha256'] == predictions_hash, 'prediction receipt changed')
            audit.check_values(row['metrics'],probability_metrics(probs,logits,labels,row['tail_classes']),
                               str(folder))
            save_npz(str(witness),probabilities=probs)
            immutable_fields = dict(predictions_sha256=predictions_hash, probabilities_sha256=sha_file(witness))
            save_json(immutable_fields,str(receipt))
        need(read(receipt) == dict(predictions_sha256=predictions_hash,probabilities_sha256=sha_file(witness)),
             f'probability witness changed: {folder}')
    return witness


def score(args,cells,d,a,s):
    score_one(args,cells,d,a,s)
    folder = args.root/'scores'/cell_name(d,a,s)
    probability_witness(folder,sha_file(folder/'predictions.npz'),create=True)


def collect(root, protocol, cells):
    domains = {}
    for d in DOMAINS:
        tables, arm_metrics, source_stats = {},{},{}
        for a in ARMS:
            observations, origin = {},{}
            for s in SEEDS:
                key = cell_name(d,a,s)
                folder = root/'scores'/key
                outcome = read(folder/'outcome.json')
                need(outcome['fit'] == cells[key] and outcome['test_sha256'] == list(TEST[d][1:])
                     and outcome['n'] == TEST[d][0] and outcome['predictions_sha256'] == sha_file(folder/'predictions.npz'),
                     f'score mismatch: {key}')
                probability_witness(folder,outcome['predictions_sha256'])
                input_record = read(pool_path(root,d,a,s).with_suffix('.json'))
                need(input_record['pool_sha256'] == cells[key]['identity']['pool_sha256'], f'pool changed: {key}')
                origin[str(s)] = dict(pool_sha256=input_record['pool_sha256'], class_stats=input_record['class_stats'])
                observations[s] = outcome['metrics']
            arm_metrics[a] = observations
            source_stats[a] = origin
            tables[a] = dict(
                mean={k:float(np.mean([m[k] for m in observations.values()])) for k in SCALARS},
                seed_sd={k:float(np.std([m[k] for m in observations.values()],ddof=1)) for k in SCALARS},
                mean_per_class={k:np.mean([m[k] for m in observations.values()],axis=0).tolist() for k in CLASS_METRICS},
                primary_by_seed={str(s):observations[s]['primary'] for s in SEEDS},
            )
        contrasts = {a:{BASELINE:{m:paired_delta(arm_metrics[a],arm_metrics[BASELINE],m) for m in SCALARS}}
                     for a in METHODS}
        domains[d] = dict(test_n=TEST[d][0], test_counts=outcome['test_counts'],tail_classes=outcome['tail_classes'],
                          added_counts=quota(d), arms=tables, paired_differences=contrasts, pool_sources=source_stats)
    return dict(protocol_sha256=protocol, seal_sha256=sha_file(root/'model_seal.json'),
                domains=domains,n_fits=len(cells),comparison_scope=SCOPE,uncertainty=UNCERTAINTY)


def summarize(args, protocol):
    cells = sealed(args,protocol)
    immutable(args.root/'summary.json',collect(args.root,protocol,cells))
    log(f'Wrote {args.root/"summary.json"}')


def verify(args, protocol):
    cells = sealed(args,protocol)
    root = args.root
    summary = audit.verify_inventory(root,set(cells))
    need(summary == collect(root,protocol,cells), 'sealed summary differs from recomputed contrasts or source records')
    for d in DOMAINS:
        train_counts = TRAIN_COUNTS[d]
        test_y,case_ids = audit.official_data(args.data_dir,d)
        tail = np.argsort(train_counts,kind='stable')[:3]
        for a,s in product(ARMS,SEEDS):
            name = cell_name(d,a,s)
            _,_,pool_hash = load_pool(root,d,a,s)
            fit_record = checked_fit(root,protocol,d,a,s,pool_hash)
            need(cells[name] == fit_record, f'sealed fit record differs: {name}')
            state = torch.load(root/'fits'/name/'classifier.pt',map_location='cpu',weights_only=True)
            need(state['identity'] == fit_record['identity'] and state['model'], f'weight identity differs: {name}')
            scored = root/'scores'/name
            row = read(scored/'outcome.json')
            with np.load(scored/'predictions.npz',allow_pickle=False) as z:
                need(set(z.files) == {'index','logits','labels',*case_ids} and np.array_equal(z['labels'],test_y)
                     and np.array_equal(z['index'],np.arange(len(test_y))) and
                     all(np.array_equal(z[k],v) for k,v in case_ids.items()), f'official cases differ: {name}')
                logits = z['logits']
            need(logits.shape == (len(test_y),len(train_counts)) and logits.dtype.kind == 'f' and
                 np.isfinite(logits).all(), f'invalid saved predictions: {name}')
            need(row['tail_classes'] == tail.tolist() and
                 row['test_counts'] == np.bincount(test_y,minlength=len(train_counts)).tolist(), f'class identities differ: {name}')
            with np.load(scored/'score_probabilities.npz',allow_pickle=False) as w:
                prob = w['probabilities']
            reference = logits.astype(np.float64)
            reference = np.exp(reference-reference.max(axis=1,keepdims=True))
            reference /= reference.sum(axis=1,keepdims=True)
            need(prob.dtype == np.float32 and prob.shape == logits.shape and
                 np.allclose(prob,reference,rtol=1e-5,atol=1e-12), f'softmax witness disagrees with logits: {name}')
            recalculated = probability_metrics(prob,logits,test_y,tail)
            need(set(row['metrics']) == set(recalculated), f'metric inventory differs: {name}')
            for metric,value in recalculated.items():
                audit.check_values(row['metrics'][metric],value,f'{name}/{metric}',
                                   1e-10)
    print(json.dumps(dict(verified=True,n_pools=len(cells),n_classifiers=len(cells),
                          summary_sha256=sha_file(root/'summary.json'),protocol_sha256=protocol)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for action in ('protocol','fit','seal','score','summarize','verify'):
        p = sub.add_parser(action)
        p.add_argument('--root','--out-dir',type=Path,default=ROOT)
        p.add_argument('--data-dir',type=Path,default=Path('data'))
        if action in ('fit','score'):
            p.add_argument('--domain',choices=DOMAINS,required=action=='fit')
            p.add_argument('--arm',choices=ARMS,required=action=='fit')
            p.add_argument('--seed',type=int,choices=SEEDS,required=action=='fit')
    args = parser.parse_args()
    if args.action=='verify':
        need(read(args.root/'trial_protocol.json') == protocol_fields(), 'code or protocol differs from archive')
        verify(args,sha_file(args.root/'trial_protocol.json'))
        return
    protocol = freeze_protocol(args.root)
    if args.action=='score':
        cells = sealed(args,protocol)
        for d,a,s in product((args.domain,) if args.domain else DOMAINS,
                             (args.arm,) if args.arm else ARMS,(args.seed,) if args.seed else SEEDS):
            score(args,cells,d,a,s)
    elif args.action!='protocol':
        {'fit':fit,'seal':seal,'summarize':summarize}[args.action](args,protocol)


if __name__=='__main__':
    main()
