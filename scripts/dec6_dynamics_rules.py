"""Selection, independent refits and locked evaluation for dec6_dynamics.py."""
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dec6_dynamics import RULES, STEPS, artificial_labels, check, exclusive, prepare, probe_path, sha_file
from medsyn import classifier, metrics
from medsyn.utility_proxy import array_hash
from medsyn.utils import get_device, log, save_json, save_npz, save_torch, to_float

SELECTION_SEED = 620603
VALIDATION_SEED = 620612


def trajectory(args, variant, labels, ids, source):
    path = probe_path(args, variant)
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z['metadata']))
        check(all(m[k] == v for k,v in source.items()) and m['threshold_set'] == variant and m['seed'] == args.seed
              and m['smoke'] == args.smoke and int(z['trained_steps']) == m['cfg']['steps'],
              f'unexpected probe identity or incomplete training: {path}')
        k = len(source['quotas'])
        marked, _ = artificial_labels(labels,k,variant,args.seed)
        expected_steps = tuple(range(1,11)) if args.smoke else STEPS
        zlog = z['logits']
        check(np.array_equal(z['labels'], labels) and np.array_equal(z['pool_ids'], ids)
              and np.array_equal(z['artificial'], marked) and np.array_equal(z['steps'], expected_steps)
              and zlog.dtype == np.float16 and zlog.shape == (len(expected_steps),len(ids),k+int(variant!='none'))
              and np.isfinite(zlog).all(), 'invalid trajectory arrays')
    return zlog.astype(np.float32), marked


def margins(z, y):
    i = np.arange(len(y))
    own = z[:,i,y].copy()
    z[:,i,y] = -np.inf
    competitor = z.max(axis=2)
    z[:,i,y] = own
    return (own - competitor).mean(axis=0)


def cartography(args, labels, ids, source):
    z,_ = trajectory(args,'none',labels,ids,source)
    z -= z.max(axis=2, keepdims=True)
    np.exp(z,out=z)
    probs = z[:,np.arange(len(labels)),labels] / z.sum(axis=2)
    conf, variability = probs.mean(axis=0), probs.std(axis=0)
    times = np.arange(len(probs),dtype=np.float32)
    times -= times.mean()
    slope = (times @ probs) / (times @ times)
    hard, decline, ambiguous = (np.zeros(len(labels),bool) for _ in range(3))
    for c in np.unique(labels):
        i = np.flatnonzero(labels == c)
        hard[i] = (conf[i] <= np.quantile(conf[i],.25)) & (variability[i] <= np.quantile(variability[i],.5))
        decline[i] = (slope[i] < 0) & (slope[i] <= np.quantile(slope[i],.1))
        ambiguous[i] = variability[i] >= np.quantile(variability[i],.67)
    return dict(conf=conf, variability=variability, slope=slope, hard=hard, declining=decline,
                ambiguous=ambiguous, easy=~(hard|decline|ambiguous))


def crossed_aum(args, labels, ids, source):
    runs = {}
    cuts = {}
    for variant in ('A','B'):
        z, marked = trajectory(args, variant, labels, ids, source)
        k = len(source['quotas'])
        relabeled = labels.copy()
        relabeled[marked] = k
        aum = margins(z,relabeled)
        cuts[variant] = float(np.quantile(aum[marked],.99))
        runs[variant] = (aum,marked)
    a, marked_a = runs['A']
    b, marked_b = runs['B']
    check(not (marked_a & marked_b).any(), 'pseudo-label control sets overlap')
    # A evaluates every natural-label case except its controls. B evaluates those controls.
    score = np.where(marked_a,b,a)
    cutoff = np.where(marked_a,cuts['B'],cuts['A'])
    return score, score < cutoff, cuts


def weights_model(path, k, smoke):
    model = classifier.build(k)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(torch.device('cpu') if smoke else get_device()).eval()


def verifier_scores(args, synth, labels, ids, signature):
    check(args.verifier is not None, '--verifier with frozen real-only plain classifier weights is required')
    out = args.out_dir / 'static_verifier.npz'
    key = dict(verifier_sha256=sha_file(args.verifier), pool_id_sha256=array_hash(ids),
               candidate_x_sha256=array_hash(synth), pool_sha256=signature['pool_sha256'])
    with exclusive(out.with_suffix('.lock')):
        if not out.is_file():
            model = weights_model(args.verifier,len(signature['quotas']),args.smoke)
            z = classifier.predict(model,to_float(synth),batch_size=512).float()
            log_p = z.log_softmax(dim=1)
            p = log_p.exp()
            conf = p[torch.arange(len(labels)), torch.from_numpy(labels)]
            entropy = -(p*log_p).sum(dim=1)
            save_npz(str(out), metadata=json.dumps(key), conf=conf.numpy(), entropy=entropy.numpy())
        with np.load(out,allow_pickle=False) as z:
            check(json.loads(str(z['metadata'])) == key, 'frozen verifier or candidate cache conflicts')
            scores = z[args.rule]
            check(scores.shape == labels.shape and np.isfinite(scores).all(), 'invalid static scores')
    return scores, key


def choose(labels, quotas, seed, rule, scores=None, dynamic=None, flag=None):
    selected, padded = [], []
    for c, n in enumerate(quotas):
        i = np.flatnonzero(labels == c)
        rng = np.random.default_rng(np.random.SeedSequence([SELECTION_SEED,seed,c]))
        perm = rng.permutation(i)
        nfill = 0
        if rule in ('conf','entropy','ambiguous'):
            s = dynamic['variability'] if rule == 'ambiguous' else scores
            # Stable comparisons in pool/candidate order; randomness is reserved for random-draw rules.
            chosen = i[np.argsort(-s[i],kind='stable')[:n]]
        elif rule == 'random':
            chosen = perm[:n]
        else:
            if rule == 'aum':
                rejected = flag
            elif rule == 'drop_hard':
                rejected = dynamic['hard']
            else:
                rejected = dynamic['hard'] | dynamic['declining']
            chosen = perm[~rejected[perm]][:n]
            nfill = n-len(chosen)
            if nfill:
                excluded = i[rejected[i]]
                order = np.argsort(-dynamic['conf'][excluded],kind='stable')
                chosen = np.concatenate([chosen,excluded[order[:nfill]]])
        check(len(chosen) == n and len(np.unique(chosen)) == n, f'failed to fill class {c} quota')
        selected.append(chosen)
        padded.append(int(nfill))
    return np.sort(np.concatenate(selected)), padded


def selection_path(args):
    return args.out_dir / f'sel_s{args.seed}_{args.rule}.npz'


def select(args):
    _, _, synth, labels, ids, source = prepare(args)
    scores, dynamic, flag = None,None,None
    detail = dict(source=source, seed=args.seed, rule=args.rule, selection_seed=SELECTION_SEED, smoke=args.smoke)
    if args.rule in ('conf','entropy'):
        scores,detail['verifier'] = verifier_scores(args,synth,labels,ids,source)
    if args.rule not in ('random','conf','entropy'):
        dynamic = cartography(args,labels,ids,source)
        detail['probe_none_sha256'] = sha_file(probe_path(args,'none'))
        detail['region_counts'] = {region:np.bincount(labels[dynamic[region]],minlength=len(source['quotas'])).tolist()
                                   for region in ('hard','declining','ambiguous','easy')}
    if args.rule == 'aum':
        _,flag,detail['aum_cutoffs'] = crossed_aum(args,labels,ids,source)
        detail['aum_rejected'] = np.bincount(labels[flag],minlength=len(source['quotas'])).tolist()
        detail['probe_aum_sha256'] = {v:sha_file(probe_path(args,v)) for v in ('A','B')}
    chosen, detail['backfilled'] = choose(labels,source['quotas'],args.seed,args.rule,scores,dynamic,flag)
    detail['selected_pool_ids_sha256'] = array_hash(ids[chosen])
    out = selection_path(args)
    with exclusive(out.with_suffix('.lock')):
        if out.is_file():
            with np.load(out,allow_pickle=False) as previous:
                check(json.loads(str(previous['metadata'])) == detail and np.array_equal(previous['indices'],chosen),
                      'conflicting selection output')
        else:
            save_npz(str(out), metadata=json.dumps(detail), indices=chosen, pool_ids=ids[chosen], labels=labels[chosen])
        save_json(detail,str(out.with_suffix('.json')))
    log(f'{args.rule}: kept {len(chosen)}, backfilled {detail["backfilled"]}')


def val_parts(labels):
    rng = np.random.default_rng(VALIDATION_SEED)
    tune, lock = [],[]
    for c in np.unique(labels):
        perm = rng.permutation(np.flatnonzero(labels == c))
        middle = len(perm)//2
        check(middle > 0, f'validation class {c} has fewer than two images')
        tune.append(perm[:middle])
        lock.append(perm[middle:])
    return np.sort(np.concatenate(tune)), np.sort(np.concatenate(lock))


def fit_paths(args):
    name = f'fit_s{args.seed}_{args.rule}_{args.mode}'
    return args.out_dir / (name+'.pt'), args.out_dir / (name+'_tune.json')


def metrics_for(args, model, split, counts):
    with np.load(args.data,allow_pickle=False) as d:
        key = 'test' if split == 'test' else 'val'
        labels = d[key+'_y'].reshape(-1)
        if key == 'val':
            tune, lock = val_parts(labels)
            ids = tune if split == 'tune' else lock
        else:
            ids = np.arange(len(labels))
        x = d[key+'_x'][ids]
        y = labels[ids]
    logits = classifier.predict(model,to_float(x),batch_size=512)
    values = metrics.classification(logits,y,len(counts))
    tail = np.argsort(counts,kind='stable')[:3]
    values['tail_classes'] = tail.tolist()
    for metric in ('f1','recall','auc'):
        values['tail_'+metric] = float(np.mean(np.asarray(values[metric])[tail]))
    values['head_recall'] = values['recall'][int(np.argmax(counts))]
    values['primary'] = float((values['balanced_acc'] + values['tail_f1'])/2)
    return dict(split=split, split_seed=VALIDATION_SEED if key=='val' else None,
                split_ids_sha256=array_hash(ids), images_sha256=array_hash(x), labels_sha256=array_hash(y),
                n=len(y),metrics=values)


def train(args):
    real, y, synth, sy, ids, source = prepare(args)
    with np.load(selection_path(args), allow_pickle=False) as z:
        chosen, meta = z['indices'],json.loads(str(z['metadata']))
        check(meta['source'] == source and meta['rule'] == args.rule and meta['seed'] == args.seed
              and meta['smoke'] == args.smoke and np.array_equal(z['pool_ids'],ids[chosen])
              and np.array_equal(z['labels'],sy[chosen]) and np.array_equal(np.unique(chosen),chosen)
              and np.array_equal(np.bincount(sy[chosen],minlength=len(source['quotas'])),source['quotas']),
              'selected rows do not match requested allocation or candidate set')
    cfg = dict(classifier.DEFAULTS, seed=args.seed, mode=args.mode)
    if args.smoke:
        torch.set_num_threads(1)
        cfg.update(steps=12, batch_size=4)
    protocol = dict(source=source, seed=args.seed, rule=args.rule, mode=args.mode, smoke=args.smoke,
                    selected_ids_sha256=array_hash(ids[chosen]), selection_sha256=sha_file(selection_path(args)),
                    classifier_sha256=sha_file(Path(classifier.__file__)), cfg=cfg)
    fit, result = fit_paths(args)
    with exclusive(fit.with_suffix('.lock')):
        if fit.is_file():
            state = torch.load(fit,map_location='cpu',weights_only=True)
            check(state['metadata']==protocol, 'existing independent fit has a different configuration')
            model = classifier.build(len(source['quotas']))
            model.load_state_dict(state['model'])
            model.to(torch.device('cpu') if args.smoke else get_device()).eval()
        else:
            device_override = patch.object(classifier,'get_device',return_value=torch.device('cpu')) if args.smoke else nullcontext()
            with device_override:
                model = classifier.train(to_float(real),torch.from_numpy(y),len(source['quotas']),to_float(synth[chosen]),
                                         torch.from_numpy(sy[chosen]),cfg=cfg)
            save_torch(dict(metadata=protocol,model=model.state_dict()),str(fit))
        identity = dict(generator=args.out_dir.name,seed=args.seed,rule=args.rule,mode=args.mode,fit_sha256=sha_file(fit))
        identity_path = fit.with_name(fit.stem+'_identity.json')
        identity_detail = dict(identity=identity,protocol=protocol)
        if identity_path.exists():
            check(json.loads(identity_path.read_text())==identity_detail, 'conflicting model identity')
        else:
            save_json(identity_detail,str(identity_path))
        if getattr(args,'fit_only',False):
            return
        if result.exists():
            previous = json.loads(result.read_text())
            check(previous['protocol']==protocol and previous['fit_sha256']==identity['fit_sha256'],
                  'conflicting existing development outcome')
            return
        scores = metrics_for(args,model,'tune',source['real_counts'])
        save_json(dict(protocol=protocol,fit_sha256=identity['fit_sha256'],**scores),str(result))
        log(f'{result.name} primary={scores["metrics"]["primary"]:.5f}')


def evaluate(args):
    # Lock labels and official test are only scored by this explicit command, on pre-existing nominated fits.
    fit, _ = fit_paths(args)
    digest = sha_file(fit)
    raw = args.nomination.read_bytes()
    import hashlib
    nomination_sha = hashlib.sha256(raw).hexdigest()
    nominations = json.loads(raw)['nominations']
    key = dict(generator=args.out_dir.name, seed=args.seed, rule=args.rule, mode=args.mode, fit_sha256=digest)
    check(key in nominations, 'fit is absent from the explicit nomination lock')
    # Bind the first explicit nomination to this generator directory, across all arms and both evaluation splits.
    binding = args.out_dir/'evaluation_nomination.json'
    with exclusive(binding.with_suffix('.lock')):
        if binding.exists():
            check(json.loads(binding.read_text())==dict(sha256=nomination_sha), 'evaluation nomination was already fixed')
        else:
            save_json(dict(sha256=nomination_sha),str(binding))
    state = torch.load(fit,map_location='cpu',weights_only=True)
    protocol = state['metadata']
    check(protocol['seed'] == args.seed and protocol['rule'] == args.rule and protocol['mode'] == args.mode
          and protocol['smoke'] == args.smoke, 'fit and evaluation request differ')
    real, labels = read_training_identity(args.data)
    check(real == protocol['source']['train_x'] and labels == protocol['source']['train_y'], 'dataset/fit mismatch')
    counts = protocol['source']['real_counts']
    out = fit.with_name(fit.stem+'_'+args.split+'.json')
    with exclusive(out.with_suffix('.lock')):
        if out.is_file():
            d = json.loads(out.read_text())
            check(d['protocol']==protocol and d['fit_sha256']==digest and d['split']==args.split
                  and d['nomination_sha256']==nomination_sha, 'different evaluation previously stored')
            return
        model = classifier.build(len(counts))
        model.load_state_dict(state['model'])
        model.to(torch.device('cpu') if args.smoke else get_device()).eval()
        score = metrics_for(args,model,args.split,counts)
        save_json(dict(protocol=protocol,fit_sha256=digest,nomination_sha256=nomination_sha, **score),str(out))
    log(f'Scored nominated fit on {args.split}: {out}')


def read_training_identity(path):
    from dec6_dynamics import read_xy
    x,y = read_xy(path,'train_x','train_y')
    return array_hash(x),array_hash(y)


def mechanism(args):
    _, _, synth, labels, ids, source = prepare(args)
    d = cartography(args,labels,ids,source)
    aum, flag, cuts = crossed_aum(args,labels,ids,source)
    oracle = weights_model(args.oracle,len(source['quotas']),args.smoke)
    oracle_y = classifier.predict(oracle,to_float(synth),batch_size=512).argmax(1).numpy()
    # B2 must be the frozen verifier's entropy selection, never an oracle ranking.
    with np.load(args.out_dir / f'sel_s{args.seed}_entropy.npz',allow_pickle=False) as entropy:
        meta = json.loads(str(entropy['metadata']))
        check(meta['source']==source and meta['seed']==args.seed and meta['rule']=='entropy'
              and np.array_equal(ids[entropy['indices']],entropy['pool_ids']), 'invalid B2 selection')
        b2 = np.zeros(len(ids),bool)
        b2[entropy['indices']] = True
    regions = dict(all=np.ones(len(ids),bool), hard=d['hard'], declining=d['declining'],
                   ambiguous=d['ambiguous'], easy=d['easy'], aum_suspect=flag, entropy_selected=b2)
    def summarize(mask):
        n = int(mask.sum())
        nerr = int(np.sum((oracle_y!=labels)&mask))
        return dict(total=n,disagree=nerr,rate=nerr/n if n else None)
    summary = {key:dict(total=summarize(mask),by_class=[summarize(mask & (labels==c)) for c in range(len(source['quotas']))])
               for key,mask in regions.items()}
    out = args.out_dir / f'mechanism_s{args.seed}'
    save_json(dict(seed=args.seed,source=source,oracle_sha256=sha_file(args.oracle),aum_cutoffs=cuts,regions=summary),
              str(out)+'.json')
    save_npz(str(out)+'.npz',pool_ids=ids,labels=labels,oracle_y=oracle_y,aum=aum,aum_suspect=flag,**d)
    log(f'Saved oracle agreement summaries and data map coordinates under {out}')
