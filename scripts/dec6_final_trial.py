"""Prospectively compare a shortlist on Path lock validation, then refit on fresh seeds and score official tests.

Paths in the input spec are relative to the project working directory. seal never reads test data.
Each blocking file is atomic, and re-running a completed cell leaves its weights and outcomes unchanged.
"""
import argparse
import fcntl
import hashlib
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from medsyn import allocate, classifier, metrics
from medsyn.utility_proxy import array_hash
from medsyn.utils import get_device, log, save_json, save_npz, save_torch, to_float
from dec6_dynamics import sha_file
from dec6_dynamics_rules import val_parts


PATH, SKIN = 'pathmnist_lt100','dermamnist_c'
# Prepared 32px arrays, verified against the December protocol (skin uses the corrected lesion-level split).
TRAIN = {
    PATH:('4c5025f6428ec63e1072f767d7e11ad5cf8bb7612348ffff6beb4709346bb4f4',
          '7ead2dd6211484496d119cb0149d8b254ac2423c00103c88cc6a0b5c2a4c75f0'),
    SKIN:('3c7779b1009803050953611f64ac98ecbff805ec2460d83fb09a1c42d8ae8e0f',
          '143f92203430195f6d8cedb2329525514d5db4f7fdee8801be8c1743708ccd28')}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


@contextmanager
def guard(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with Path(str(path)+'.lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        yield


def immutable(path, content):
    with guard(path):
        if path.exists():
            need(read(path)==content, f'previously frozen content differs: {path}')
        else:
            save_json(content,str(path))


def valid_ids(group):
    return len(group)==len(set(group)) and all(isinstance(v,str) and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*',v) for v in group)


def train_arrays(path):
    with np.load(path,allow_pickle=False) as z:
        x,y=z['train_x'],z['train_y'].reshape(-1)
    need(x.shape==(len(y),32,32,3) and x.dtype==np.uint8 and y.dtype.kind in 'iu','unexpected training tensors')
    y=y.astype(np.int64,copy=False)
    counts=np.bincount(y)
    need(len(counts)>=2 and np.all(counts>0),'target labels must be contiguous and all present')
    return x,y,dict(train_x=array_hash(x),train_y=array_hash(y),counts=counts.tolist())


def val_indices(data, y):
    present=['val_tune_idx' in data,'val_lock_idx' in data]
    need(present[0]==present[1],'incomplete provided validation partition')
    if not present[0]:
        a,b=val_parts(y)
        return a,b,'class-stratified permutation 620612'
    a,b=(data[k].reshape(-1) for k in ('val_tune_idx','val_lock_idx'))
    need(a.dtype.kind in 'iu' and b.dtype.kind in 'iu'
         and np.array_equal(np.sort(np.concatenate([a,b])),np.arange(len(y))),'provided partitions overlap or omit cases')
    if 'val_lesion_id' in data:
        lesions=data['val_lesion_id']
        need(not np.intersect1d(lesions[a],lesions[b]).size,'a skin lesion appears in both halves')
    return a.astype(np.int64),b.astype(np.int64),'provided dataset indices'


def controls(spec):
    conditional=[a for group in spec.get('controls_by_winner',{}).values() for a in group]
    return list(dict.fromkeys(spec['shortlist']+spec['controls']+conditional))


def validate_spec(spec, smoke):
    arms, domains=spec['arms'],spec['domains']
    source=spec['source_domain']
    need(source==PATH and set(domains)<=set(TRAIN) and source in domains,'Path must be the sole selection domain')
    need(valid_ids(arms) and valid_ids(spec['shortlist']) and bool(spec['shortlist']) and valid_ids(spec['controls'])
         and set(controls(spec))==set(arms),'shortlist and controls must name all specified arms; shortlist order breaks ties')
    for winner_id,extras in spec.get('controls_by_winner',{}).items():
        need(winner_id in spec['shortlist'] and valid_ids(extras),'unknown conditional control branch')
    ds,ls,fs=(spec[k] for k in ('development_seeds','lock_seeds','final_seeds'))
    need(all(type(v) is int and v>=0 for v in ds+ls+fs) and len(ds+ls+fs)==len(set(ds+ls+fs))
         and len(ls)==len(fs) and len(fs)>=(1 if smoke else 2),
         'use equal numbers of paired lock and final seeds, all distinct from development and from each other')
    for name, arm in arms.items():
        need(arm['kind'] in ('real','copy','pool') and arm['mode'] in ('plain','logit_adjust')
             and type(arm.get('colour',False)) is bool,f'invalid classifier arm {name}')
    for name,d in domains.items():
        need(d['final_generators'] and valid_ids(d['final_generators']) and 'shared' not in d['final_generators'],
             'final generators must be unique identifiers')
        if name==source:
            need(d['lock_generators'] and valid_ids(d['lock_generators']) and 'shared' not in d['lock_generators'],
                 'source lock generators must be uniquely named')


def asset_path(s, domain, gen, arm, stage, seed, pair, spec):
    return Path(s.format(domain=domain,gen=gen,arm=arm,stage=stage,seed=seed,pair=pair,
                         lock_seed=spec['lock_seeds'][pair],final_seed=spec['final_seeds'][pair]))


def slots(spec, stage, finalists):
    domains=[spec['source_domain']] if stage=='lock' else list(spec['domains'])
    result=[]
    for domain in domains:
        d=spec['domains'][domain]
        for arm in finalists:
            gens=d[stage+'_generators'] if spec['arms'][arm]['kind']=='pool' else ['shared']
            for gen in gens:
                for pair,seed in enumerate(spec[stage+'_seeds']):
                    result.append((domain,gen,arm,seed,pair))
    return result


def key(domain,gen,arm,seed):
    return f'{domain}/{gen}/{arm}/s{seed}'


def quota(name, counts):
    if name=='topup2':
        return allocate.allocate(counts,2*sum(counts),'topup').tolist()
    if name=='none':
        return [0]*len(counts)
    need(isinstance(name,list) and len(name)==len(counts) and all(type(n) is int and n>=0 for n in name),'invalid class quota')
    return name


def input_bindings(spec, train_meta, stage, finalists):
    cached, inputs, owners={}, {}, {}
    def sha(path):
        if path not in cached:
            cached[path]=sha_file(path)
        return cached[path]
    for domain,g,arm,s,pair in slots(spec,stage,finalists):
        method=spec['arms'][arm]
        kind=method['kind']
        base=dict(kind=kind,mode=method['mode'],colour=method.get('colour',False),
                  generator=g,domain=domain,arm=arm,seed=s,pair=pair,train=train_meta[domain])
        if kind=='real':
            base['quotas']=quota('none',train_meta[domain]['counts'])
        elif kind=='copy':
            amount=method.get('quotas','topup2')
            if isinstance(amount,dict):
                amount=amount[domain]
            base['quotas']=quota(amount,train_meta[domain]['counts'])
            if 'copy_seed' in method:
                need(type(method['copy_seed']) is int and method['copy_seed']>=0,'invalid real-copy sampling seed')
                base['copy_seed']=method['copy_seed']
        else:
            origin=spec['domains'][domain]['pools'][g][arm]
            if stage in origin:
                origin=origin[stage]
            source={name:asset_path(origin[name],domain,g,arm,stage,s,pair,spec)
                    for name in ('pool','selection','origin') if origin.get(name)}
            need('pool' in source,f'missing pool for {domain} {arm}')
            for n,path in source.items():
                base[n]=str(path)
                base[n+'_sha256']=sha(path)
            need(owners.setdefault(base['pool_sha256'],domain)==domain,'same synthetic pool was bound to distinct training domains')
            if 'quotas' in origin:
                base['quotas']=quota(origin['quotas'],train_meta[domain]['counts'])
        inputs[key(domain,g,arm,s)]=base
    return inputs


def seal(args):
    spec=read(args.spec)
    validate_spec(spec,args.smoke)
    training={}
    for domain,d in spec['domains'].items():
        _,_,m=train_arrays(d['data'])
        need(args.smoke or (m['train_x'],m['train_y'])==TRAIN[domain],f'wrong prepared training data for {domain}')
        training[domain]=m
    need(len({m['train_x'] for m in training.values()})==len(training),'two domains share training arrays')
    evidence={p:sha_file(Path(p)) for p in spec.get('nomination_files',[])}
    source=spec['domains'][spec['source_domain']]['data']
    with np.load(source,allow_pickle=False) as z:
        y=z['val_y'].reshape(-1)
        tune,lock,rule=val_indices(z,y)
    block=dict(kind='source_shortlist',version=1,spec=spec,smoke=args.smoke,training=training,
               validation=dict(rule=rule,tune_ids=array_hash(tune),lock_ids=array_hash(lock)),
               evidence_sha256=evidence,classifier_sha256=sha_file(Path(classifier.__file__)),
               input_bindings=input_bindings(spec,training,'lock',controls(spec)))
    immutable(args.out_dir/'shortlist.json',block)
    log(f'Frozen {len(block["input_bindings"])} source lock training slots')


def plan_for(root, stage):
    shortlist=read(root/'shortlist.json')
    if stage=='lock':
        return shortlist,shortlist['input_bindings'],sha_file(root/'shortlist.json')
    plan=read(root/'test_protocol.json')
    need(plan['shortlist_sha256']==sha_file(root/'shortlist.json') and plan['winner_sha256']==sha_file(root/'winner.json'),
         'test protocol differs from sealed source selection')
    return shortlist,plan['input_bindings'],sha_file(root/'test_protocol.json')


def additions(row, real,y):
    kind=row['kind']
    if kind=='real':
        return None,None,row['quotas']
    if kind=='copy':
        if 'copy_seed' in row:
            parts=[np.random.default_rng(np.random.SeedSequence([row['copy_seed'],c])).choice(
                    np.flatnonzero(y==c),size=n,replace=True) for c,n in enumerate(row['quotas'])]
        else:
            parts=[np.resize(np.flatnonzero(y==c),n) for c,n in enumerate(row['quotas'])]
        ids=np.concatenate(parts)
        return to_float(real[ids]),torch.from_numpy(y[ids]),row['quotas']
    for field in ('pool','selection','origin'):
        if field in row:
            need(sha_file(Path(row[field]))==row[field+'_sha256'],f'bound {field} changed')
    if 'origin' in row:
        origin=read(Path(row['origin']))
        if 'train_x_sha256' in origin:
            # The anchor scripts and utility proxy use different documented array-hash encodings.
            alt=hashlib.sha256()
            alt.update(str(real.dtype).encode())
            alt.update(np.asarray(real.shape,dtype='<i8').tobytes())
            alt.update(memoryview(np.ascontiguousarray(real)).cast('B'))
            need(origin['train_x_sha256'] in (row['train']['train_x'],alt.hexdigest()),'pool origin has another training domain')
        elif 'train_x' in origin:
            need(origin['train_x']==row['train']['train_x'],'pool origin has another training domain')
        elif 'args' in origin and 'data' in origin['args']:
            generator_data=Path(origin['args']['data']).stem
            need(generator_data in (row['domain'],row['domain']+'_g2',row['domain']+'_g3'),
                 'generator origin was trained on another named dataset')
    with np.load(row['pool'],allow_pickle=False) as z:
        x,sy=z['images'],z['labels'].reshape(-1)
        need(x.dtype==np.uint8 and x.shape==(len(sy),32,32,3) and sy.dtype.kind in 'iu','invalid synthetic pool arrays')
        if 'metadata' in z:
            meta=json.loads(str(z['metadata']))
            if 'train_x' in meta:
                need(meta['train_x']==row['train']['train_x'] and meta['train_y']==row['train']['train_y'],
                     'candidate pool was made for different training arrays')
        if 'selection' in row:
            with np.load(row['selection'],allow_pickle=False) as selected:
                ids=selected['indices']
                need(ids.ndim==1 and ids.dtype.kind in 'iu' and len(np.unique(ids))==len(ids)
                     and np.all((ids>=0)&(ids<len(sy))), 'selection is not a valid subset of this pool')
                need(np.array_equal(sy[ids],selected['labels']),'selection and pool labels differ')
                if 'pool_ids' in selected:
                    need('pool_ids' in z and np.array_equal(z['pool_ids'][ids],selected['pool_ids']),
                         'selection references different source pool IDs')
                if 'metadata' in selected:
                    m=json.loads(str(selected['metadata'])).get('source',{})
                    if m:
                        need((m['train_x'],m['train_y'])==(row['train']['train_x'],row['train']['train_y']),
                             'selection was calculated in a different training domain')
                x,sy=x[ids],sy[ids]
    k=len(row['train']['counts'])
    need(len(sy)>0 and np.all((sy>=0)&(sy<k)),'invalid training target or empty selected pool')
    n=np.bincount(sy,minlength=k).tolist()
    need('quotas' not in row or row['quotas']==n,'selected image counts differ from frozen quota')
    return to_float(x),torch.from_numpy(sy.astype(np.int64,copy=False)),n


def job(args):
    spec,bindings,h=plan_for(args.out_dir,args.stage)
    lookup=key(args.domain,args.generator,args.arm,args.seed)
    need(lookup in bindings,f'cell outside fixed {args.stage} plan: {lookup}')
    row=bindings[lookup]
    folder=args.out_dir/args.stage/args.domain/args.generator/args.arm/f's{args.seed}'
    return spec,row,h,folder


def fit(args):
    block,row,h,folder=job(args)
    path=folder/'classifier.pt'
    identity=dict(stage=args.stage,plan_sha256=h,domain=args.domain,generator=args.generator,arm=args.arm,
                  seed=args.seed,train=row['train'],classifier_sha256=sha_file(Path(classifier.__file__)),
                  mode=row['mode'],colour=row['colour'])
    need(identity['classifier_sha256']==block['classifier_sha256'],'classifier code changed since nomination')
    cfg=dict(classifier.DEFAULTS,seed=args.seed,mode=row['mode'],colour=row['colour'])
    if block['smoke']:
        torch.set_num_threads(1)
        cfg.update(steps=3,batch_size=4)
    with guard(path):
        if path.exists() and (folder/'fit.json').exists():
            old=read(folder/'fit.json')
            need(old['identity']==identity and old['cfg']==cfg and old['weight_sha256']==sha_file(path),'existing fit differs')
            return
        # Recovery when the complete .pt exists but its small sidecar did not finish writing.
        if path.exists():
            state=torch.load(path,map_location='cpu',weights_only=True)
            need(state['identity']==identity and state['cfg']==cfg,'recovered checkpoint identity differs')
            counts=state['added_counts']
        else:
            x,y,meta=train_arrays(block['spec']['domains'][args.domain]['data'])
            need(meta==row['train'],'training archive changed; models cannot be reused across domains')
            sx,sy,counts=additions(row,x,y)
            override=patch.object(classifier,'get_device',return_value=torch.device('cpu')) if block['smoke'] else nullcontext()
            with override:
                model=classifier.train(to_float(x),torch.from_numpy(y),len(meta['counts']),sx,sy,cfg=cfg)
            save_torch(dict(identity=identity,cfg=cfg,added_counts=counts,model=model.state_dict()),str(path))
        save_json(dict(identity=identity,cfg=cfg,added_counts=counts,weight_sha256=sha_file(path)),str(folder/'fit.json'))
        log(f'Fit {args.stage}/{args.domain}/{args.generator}/{args.arm}/s{args.seed}, {cfg["steps"]} updates')


def score(args):
    block,row,h,folder=job(args)
    phase='test' if args.stage=='final' else 'lock'
    ready=args.out_dir/(phase+'_models.json')
    need(ready.exists(),f'bind all {phase} models with authorize-{phase} before scoring')
    model_lock=read(ready)
    need(model_lock[phase+'_protocol_sha256']==h,'weight authorization differs')
    fit_meta=read(folder/'fit.json')
    identity=fit_meta['identity']
    need(identity['plan_sha256']==h and identity['domain']==args.domain and identity['stage']==args.stage and
         identity['train']==row['train'] and identity['seed']==args.seed and identity['generator']==args.generator
         and identity['arm']==args.arm,'refusing to reuse an unpaired or cross-domain fitted model')
    model_path=folder/'classifier.pt'
    fit_sha=sha_file(model_path)
    need(fit_sha==fit_meta['weight_sha256'],'fitted weights changed')
    need(model_lock['weights'][key(args.domain,args.generator,args.arm,args.seed)]==fit_sha,'weights outside phase authorization')
    out=folder/'outcome.json'
    predictions=folder/'predictions.npz'
    with guard(out):
        if out.exists():
            old=read(out)
            need(old['identity']==identity and old['weight_sha256']==fit_sha and old['predictions_sha256']==sha_file(predictions),
                 'completed outcome or predictions changed')
            return
        d=block['spec']['domains'][args.domain]['data']
        _,_,actual_train=train_arrays(d)
        need(actual_train==row['train'],'evaluation dataset no longer matches checkpoint training domain')
        split='val' if args.stage=='lock' else 'test'
        with np.load(d,allow_pickle=False) as z:
            # The first access to test arrays anywhere in this program occurs after binding all final weights.
            y=z[split+'_y'].reshape(-1)
            ids=np.arange(len(y),dtype=np.int64)
            if split=='val':
                _,ids,_=val_indices(z,y)
                need(array_hash(ids)==block['validation']['lock_ids'],'source lock cases changed')
            x,y=z[split+'_x'][ids],y[ids]
            extra={field:z[split+'_'+field][ids] for field in ('image_id','lesion_id','patient_id') if split+'_'+field in z}
        state=torch.load(model_path,map_location='cpu',weights_only=True)
        need(state['identity']==identity and state['cfg']==fit_meta['cfg'],'checkpoint differs from its identity')
        k=len(row['train']['counts'])
        need(x.shape==(len(y),32,32,3) and x.dtype==np.uint8 and set(np.unique(y))==set(range(k)),
             'evaluation input, labels or class order do not match the domain model')
        model=classifier.build(k)
        model.load_state_dict(state['model'])
        model.to(torch.device('cpu') if block['smoke'] else get_device()).eval()
        logits=classifier.predict(model,to_float(x),batch_size=512)
        need(torch.isfinite(logits).all(),'evaluation yielded nonfinite scores')
        m=metrics.classification(logits,y,k)
        tail=np.argsort(row['train']['counts'],kind='stable')[:3]
        for measure in ('recall','f1','auc'):
            m['tail_'+measure]=float(np.mean(np.asarray(m[measure])[tail]))
        m['tail_classes']=tail.tolist()
        m['primary']=(m['balanced_acc']+m['tail_f1'])/2
        m['confusion_matrix']=np.bincount(y*k+logits.argmax(1).numpy(),minlength=k*k).reshape(k,k).tolist()
        save_npz(str(predictions),index=ids,labels=y,logits=logits.numpy().astype(np.float32,copy=False),**extra)
        save_json(dict(identity=identity,weight_sha256=fit_sha,predictions_sha256=sha_file(predictions),
                       case_ids_sha256=array_hash(ids),images_sha256=array_hash(x),labels_sha256=array_hash(y),
                       split='source_lock' if split=='val' else 'official_test',n=len(y),metrics=m,added_counts=fit_meta['added_counts']),
                  str(out))
        log(f'{args.stage} {args.domain} {args.arm} s{args.seed}: primary {m["primary"]:.5f}')


def bind_models(args, stage):
    block,bindings,h=plan_for(args.out_dir,stage)
    weights={}
    for name,row in bindings.items():
        folder=args.out_dir/stage/name
        fitted=read(folder/'fit.json')
        i=fitted['identity']
        need(i['plan_sha256']==h and i['stage']==stage and i['domain']==row['domain'] and i['train']==row['train']
             and i['generator']==row['generator'] and i['arm']==row['arm'] and i['seed']==row['seed']
             and fitted['cfg']['steps']==(3 if block['smoke'] else 6000),'model identity differs from frozen set')
        need(sha_file(folder/'classifier.pt')==fitted['weight_sha256'],f'weight changed: {folder}')
        weights[name]=fitted['weight_sha256']
    basename='test' if stage=='final' else 'lock'
    immutable(args.out_dir/(basename+'_models.json'),{basename+'_protocol_sha256':h,'weights':weights})


def aggregate(root, stage, arms, domains):
    block,bindings,ph=plan_for(root,stage)
    protocol='test' if stage=='final' else 'lock'
    trusted=read(root/(protocol+'_models.json'))
    need(trusted[protocol+'_protocol_sha256']==ph,'model authorization does not match phase')
    spec=block['spec']
    out, hashes={},{}
    for domain in domains:
        gens=spec['domains'][domain][stage+'_generators']
        seeds=spec[stage+'_seeds']
        cases=set()
        arm_tables={}
        for arm in arms:
            per_gen={}
            values=[]
            for g in gens:
                actual=g if spec['arms'][arm]['kind']=='pool' else 'shared'
                cell=[]
                for s in seeds:
                    name=key(domain,actual,arm,s)
                    row=bindings[name]
                    path=root/stage/name/'outcome.json'
                    d=read(path)
                    need(d['split']==('source_lock' if stage=='lock' else 'official_test') and
                         d['identity']['domain']==domain and d['identity']['train']==row['train'] and
                         d['identity']['plan_sha256']==ph and d['weight_sha256']==trusted['weights'][name]
                         and d['identity']['seed']==s and d['identity']['generator']==actual and d['identity']['arm']==arm,
                         f'outcome does not match frozen fit: {path}')
                    m=d['metrics']
                    need(abs(m['primary']-(m['balanced_acc']+m['tail_f1'])/2)<1e-12 and np.isfinite(m['primary'])
                         and np.sum(m['confusion_matrix'])==d['n'],'invalid endpoint or count')
                    cases.add((d['case_ids_sha256'],d['images_sha256'],d['labels_sha256'],d['n']))
                    hashes[name]=sha_file(path)
                    per_gen.setdefault(actual,{})[str(s)]=dict(metrics=m,added_counts=d['added_counts'])
                    cell.append(m)
                values.append(cell)
            stats={}
            for metric in ('primary','balanced_acc','macro_f1','macro_auc','tail_f1','tail_auc','tail_recall','acc'):
                a=np.array([[v[metric] for v in row] for row in values])
                stats[metric]=dict(mean=float(a.mean(axis=1).mean()),per_generator_mean=dict(zip(gens,a.mean(axis=1).tolist())),
                                   by_paired_seed=dict(zip(map(str,seeds),a.mean(axis=0).tolist())),
                                   seed_sd=float(a.mean(axis=0).std(ddof=1)) if len(seeds)>1 else None)
            arm_tables[arm]=dict(stats=stats,distinct_fits=sum(map(len,per_gen.values())),per_fit=per_gen)
        need(len(cases)==1,'comparison arms did not score the same cases')
        ids,images,labels,n=next(iter(cases))
        out[domain]=dict(case_ids_sha256=ids,images_sha256=images,labels_sha256=labels,n=n,
                         generators=gens,seeds=seeds,arms=arm_tables)
    return out,hashes


def winner(args):
    root=args.out_dir
    block=read(root/'shortlist.json')
    spec=block['spec']
    src=spec['source_domain']
    data,inputs=aggregate(root,'lock',controls(spec),[src])
    stats=data[src]['arms']
    means={a:stats[a]['stats']['primary']['mean'] for a in spec['shortlist']}
    top=max(means.values())
    eligible=[a for a in spec['shortlist'] if top-means[a]<=.005+1e-12]
    chosen=eligible[0]
    result=dict(kind='winner_from_path_lock',shortlist_sha256=sha_file(root/'shortlist.json'),
                lock_models_sha256=sha_file(root/'lock_models.json'),source_domain=src,primary='(balanced_acc + rarest-three F1)/2',
                tie_window_pp=.5,tie_order=spec['shortlist'],eligible=eligible,winner=chosen,
                final_arms=list(dict.fromkeys([chosen]+spec['controls']+spec.get('controls_by_winner',{}).get(chosen,[]))),
                summary=data,input_sha256=inputs)
    immutable(root/'winner.json',result)
    log(f'Frozen {chosen} for independent final refits, paired seeds {spec["final_seeds"]}')


def enroll_final(args):
    root=args.out_dir
    block=read(root/'shortlist.json')
    chosen=read(root/'winner.json')
    need(chosen['shortlist_sha256']==sha_file(root/'shortlist.json') and chosen['lock_models_sha256']==sha_file(root/'lock_models.json'),
         'source-analysis winner is not from this experiment')
    bind=input_bindings(block['spec'],block['training'],'final',chosen['final_arms'])
    lock_owner={r['pool_sha256']:r['domain'] for r in block['input_bindings'].values() if 'pool_sha256' in r}
    need(all(lock_owner.get(r.get('pool_sha256'),r['domain'])==r['domain'] for r in bind.values()),
         'final fitting attempts to reuse another domain synthetic pool')
    immutable(root/'test_protocol.json',dict(kind='fresh_official_test_refits',shortlist_sha256=sha_file(root/'shortlist.json'),
              winner_sha256=sha_file(root/'winner.json'),final_arms=chosen['final_arms'],
              seed_pairs=[dict(lock=l,final=f) for l,f in zip(block['spec']['lock_seeds'],block['spec']['final_seeds'])],
              input_bindings=bind))


def report(args):
    root=args.out_dir
    block=read(root/'shortlist.json')
    chosen=read(root/'winner.json')
    data,inputs=aggregate(root,'final',chosen['final_arms'],list(block['spec']['domains']))
    for d in data.values():
        arms=d['arms']
        comparisons={}
        for other in chosen['final_arms']:
            if other==chosen['winner']:
                continue
            metrics_delta={}
            for metric,v in arms[chosen['winner']]['stats'].items():
                ref=arms[other]['stats'][metric]
                diff=[v['by_paired_seed'][str(s)]-ref['by_paired_seed'][str(s)] for s in d['seeds']]
                metrics_delta[metric]=dict(mean=float(np.mean(diff)),per_seed=dict(zip(map(str,d['seeds']),diff)),
                                           generator_means={g:v['per_generator_mean'][g]-ref['per_generator_mean'][g] for g in d['generators']})
            comparisons[other]=metrics_delta
        d['winner_minus_control']=comparisons
    immutable(root/'final_outcomes.json',dict(kind='untuned_official_tests',winner=chosen['winner'],
              winner_sha256=sha_file(root/'winner.json'),model_set_sha256=sha_file(root/'test_models.json'),
              cohorts=data,input_sha256=inputs))
    log(f'Wrote {root/"final_outcomes.json"}')


def example():
    example_pool={'pool':'runs/final/{domain}/{gen}/selected_{stage}_{pair}.npz',
                  'quotas':'topup2'}
    domains={}
    for domain in (PATH,SKIN):
        d=dict(data=f'data/{domain}.npz',final_generators=['g1','g2'],
               pools={g:{'chosen_policy':example_pool} for g in ['g1','g2']})
        if domain==PATH: d['lock_generators']=['g1','g2']
        domains[domain]=d
    return dict(source_domain=PATH,development_seeds=[0,1,2],lock_seeds=[11,12,13],final_seeds=[41,42,43],
                shortlist=['real_la','chosen_policy'],controls=['real_plain','real_la'],
                arms=dict(real_plain=dict(kind='real',mode='plain'),real_la=dict(kind='real',mode='logit_adjust'),
                          chosen_policy=dict(kind='pool',mode='plain')),
                nomination_files=[],domains=domains)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('example',help='print editable shortlist specification JSON')
    for name in ('seal','jobs','fit','authorize-lock','score','freeze-winner','enroll-final','authorize-test','report'):
        p=sub.add_parser(name)
        p.add_argument('--out-dir',type=Path,required=True)
        if name=='seal':
            p.add_argument('--spec',type=Path,required=True)
            p.add_argument('--smoke',action='store_true',help='CPU-only 3 step fixture with noncanonical inputs')
        if name in ('jobs','fit','score'):
            p.add_argument('--stage',choices=('lock','final'),required=True)
        if name in ('fit','score'):
            for flag in ('domain','generator','arm'):
                p.add_argument('--'+flag,required=True)
            p.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    if args.cmd=='example':
        print(json.dumps(example(),indent=2))
    elif args.cmd=='jobs':
        _,cells,_=plan_for(args.out_dir,args.stage)
        for d in cells.values():
            print(json.dumps({k:d[k] for k in ('domain','generator','arm','seed','pair')}))
    elif args.cmd=='authorize-lock':
        bind_models(args,'lock')
    elif args.cmd=='authorize-test':
        bind_models(args,'final')
    else:
        {'seal':seal,'fit':fit,'score':score,'freeze-winner':winner,'enroll-final':enroll_final,'report':report}[args.cmd](args)


if __name__=='__main__':
    cli()
