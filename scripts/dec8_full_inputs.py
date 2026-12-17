"""Materialize one paired block of the full-dose Path or Derma-C study."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import dec6_anchors as anchors
import dec6_dynamics as dynamics
import dec6_dynamics_rules as rules
from dec6_derma_entry import partitions
from dec6_final_trial import TRAIN, need
from medsyn import classifier, diffusion
from medsyn.utility_proxy import array_hash
from medsyn.utils import get_device, log, save_json, save_npz

PATH = 'pathmnist_lt100'
SKIN = 'dermamnist_c'
ARMS = ('ordinary_random', 'drop_hard', 'i1_0.8', 'head_0.9', 'coverage_0.4', 'targeted_g3')
BLOCKS = (41, 42, 43)
QUOTAS = {PATH: [0,484,1714,2406,2795,3014,3137,3206,3244],
          SKIN: [2711,2536,2041,2882,1964,0,2866]}
EXPECTED = {
    PATH: dict(ordinary='c6e091c201ba7b5a58efb2eeadc57b5cb7408ba6c1f5a78a82191ba0d40bd162',
               g3='052916bdf2950acef9537c669fe12f1c1d0fc566cbace97bd549af0a601693f5',
               generator='a8fa44e82a3eb44072826c7e507f47d72b071d2272f86caf8b0be0cfafa57e5b',
               verifier='5a2f4c53c03eaef336d33feb39f08562e383df8f2784f43f2142398d785f8871'),
    SKIN: dict(ordinary='875dfdf16eb77ff492dab2abec3c8c74bea95327aa4d75d04c288a3232d57962',
               g3='7f4ffdf233b81782d73b469ca81509b134d5e3a0879c0a5a95dd5aa8887ee2f7',
               generator='7ee1e47ba461bcac73de8d1231df767b3231c569c4ef69180e9f2000c2c92525',
               verifier='a6559fb0dbc5c304df5b0a8f78fd6ca43bd7a165ba03cb64730bc7e72e8000ff'),
}


def sources(domain):
    prior = Path('runs/research_dec6')
    if domain == PATH:
        directory = Path('runs/pathmnist_lt100')
        return dict(ordinary=directory/'pool_r1.npz', generator=directory/'gen_r1/ema.pt',
                    verifier=directory/'exp/verifier_plain.pt', g3=prior/'path/chain0/g3_targeted/ordinary.npz')
    gen = prior/'derma_c/g1_seed0'
    return dict(ordinary=gen/'ordinary.npz', generator=gen/'ema.pt',
                verifier=prior/'unified_final/transfer_inputs/dermamnist_c/verifier_plain.pt',
                g3=Path('runs/research_dec7/replay/dermamnist_c/chain0/g3_targeted/ordinary.npz'))


def selected_sources(arm):
    if arm == 'targeted_g3':
        return ('g3',)
    if arm in ('ordinary_random', 'drop_hard'):
        return ('ordinary',)
    if arm == 'i1_0.8':
        return ('generator',)
    return ('generator','ordinary','verifier')


def locate(path):
    if path.is_file():
        return path
    raise FileNotFoundError(path)


def digest_json(value):
    import hashlib
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def class_candidates(labels, quotas, block):
    ids = []
    for c, q in enumerate(quotas):
        available = np.flatnonzero(labels == c)
        need(len(available) >= 3*q, f'class {c}: bank {len(available)} < requested {3*q}')
        rng = np.random.default_rng(np.random.SeedSequence([620601,block,c]))
        ids.append(rng.choice(available, size=3*q, replace=False))
    return np.concatenate(ids)


def draw_pool(args, train, train_y, pool, pool_y, signature, work):
    quotas = signature['quotas']
    ids = class_candidates(pool_y, quotas, args.seed)
    sy = pool_y[ids]
    source = dict(candidate_seed=[620601,args.seed], quotas=quotas,
                  train_x=signature['train_x_sha256'], train_y=signature['train_y_sha256'],
                  real_counts=np.bincount(train_y).tolist(), pool_id_sha256=array_hash(ids),
                  pool_sha256=next(iter(signature['source_sha256'].values())))
    probe_info = {}
    dynamic = None
    opt = SimpleNamespace(out_dir=work, seed=args.seed, threshold_set='none', smoke=False, eval_batch=512)
    if args.arm == 'drop_hard':
        # The original probe consumes exactly this fixed candidate block. Its own immutable
        # trajectory binds the images, row IDs, parent pool, classifier recipe and seed.
        candidate_x = pool[ids]
        with patch.object(dynamics,'prepare',return_value=(train,train_y,candidate_x,sy,ids,source)):
            dynamics.run_probe(opt)
        dynamic = rules.cartography(opt,sy,ids,source)
        probe_info['probe_sha256'] = dynamics.sha_file(dynamics.probe_path(opt,'none'))
    rule = 'drop_hard' if dynamic is not None else 'random'
    selected, padded = rules.choose(sy,quotas,args.seed,rule,dynamic=dynamic)
    out = anchors.ordinary_chunk(pool,ids[selected],0)
    out['labels'] = sy[selected]
    stats = {}
    for c,q in enumerate(quotas):
        if not q:
            continue
        mask = sy==c
        rejected = int(dynamic['hard'][mask].sum()) if dynamic is not None else 0
        stats[str(c)] = dict(candidate_count=3*q, generated=0, passed=3*q-rejected,
                             selected_generated=0, selected_ordinary=q if args.arm!='targeted_g3' else 0,
                             selected_g3=q if args.arm=='targeted_g3' else 0, selected_count=q, fallback=0,
                             hard_filtered=rejected, hard_backfilled=padded[c],
                             candidate_ids_sha256=array_hash(ids[mask]))
    return out, stats, dict(**probe_info,candidate_ids_sha256=array_hash(ids))


def anchor_ids_for(arm, target, count, y, gates, block):
    real = np.flatnonzero(y == target)
    source = target
    if arm == 'i1':
        chosen = real
    elif arm == 'coverage':
        _, real_features, _, _, _, bank_ids, bank_features = gates.for_class(target)
        need(len(bank_ids) >= 5, f'class {target}: fewer than five ordinary images passed verifier gates')
        gap = anchors.nearest(real_features,bank_features).mean(axis=1)
        chosen = real[np.argsort(-gap,kind='stable')[:int(np.ceil(.2*len(real)))]]
    else:
        counts = np.bincount(y)
        donors = np.flatnonzero((counts >= 500) & (counts > counts[target]))
        need(len(donors)>0,f'class {target}: no strictly more common eligible source')
        source = int(donors[np.argmax(gates.centers[donors] @ gates.centers[target])])
        candidates = np.flatnonzero(y == source)
        chosen = candidates[anchors.farthest(gates.train_f[candidates],min(50,len(real)),gates.centers[source])]
    order = anchors.rng_for(block,target,4).permutation(chosen)
    return np.resize(order,count), source


def make_gates(args, train, y, data_path, pool, pool_y, verifier):
    if args.domain == SKIN:
        val_y,tune,_ = partitions(data_path)
    else:
        with np.load(data_path,allow_pickle=False) as data:
            val_y=data['val_y'].reshape(-1)
        tune,_=anchors.split_source(val_y)
    val=anchors.source_images(data_path,tune)
    device=get_device()
    model=classifier.build(len(QUOTAS[args.domain])).to(device)
    model.load_state_dict(torch.load(verifier,map_location=device,weights_only=True))
    calibration=dict(tune_ids_sha256=array_hash(tune),tune_x_sha256=array_hash(val),
                     tune_y_sha256=array_hash(val_y[tune]))
    return anchors.Gates(model.eval(),train,y,val,val_y[tune],pool,pool_y),calibration


def make_anchor_part(args, c, q, train, y, unet, scheduler, pool, gates, failure_path):
    arm, value = args.arm.split('_')
    n=3*q
    strength=float(value)
    anchor_ids, source=anchor_ids_for(arm,c,n,y,gates,args.seed)
    strengths=np.full(n,strength)
    seeds=anchors.rng_for(args.seed,c,1).integers(0,2**63-1,n,dtype=np.int64)
    images,nodes=anchors.denoise(unet,scheduler,train,anchor_ids,c,strengths,seeds,256)
    generated=dict(images=images,labels=np.full(n,c),anchor_id=anchor_ids,
                   source_class=np.full(n,source),noise_seed=seeds,strength=strengths,
                   t_start=nodes,pool_id=np.full(n,-1))
    stats=dict(candidate_count=n,generated=n,source_class=source,target_class=c,
               unique_anchors=len(np.unique(anchor_ids)),candidate_noise_sha256=array_hash(seeds),
               candidate_anchor_sha256=array_hash(anchor_ids),selected_g3=0)
    if arm=='i1':
        select_rng=np.random.default_rng(np.random.SeedSequence([620603,args.seed,c]))
        kept=select_rng.permutation(n)[:q]
        return {k:v[kept] for k,v in generated.items()},dict(**stats, passed=n,selected_generated=q,
                           selected_count=q,selected_ordinary=0,fallback=0)
    real, features, radii, cutoff, conf_limit, bank_ids, bank_features=gates.for_class(c)
    vectors=anchors.cpu_vectors(gates.model,images)
    probs=anchors.probabilities(gates.model,images)
    predicted=probs.argmax(axis=1)
    eligible=(predicted==c) & (probs[:,c]>=conf_limit)
    if radii is not None:
        eligible &= anchors.nearest(vectors,features).mean(axis=1)<=cutoff
        if arm=='coverage':
            pos=np.searchsorted(real,anchor_ids)
            eligible &= 1-(vectors*features[pos]).sum(axis=1)<=radii[pos,-1]
    good=np.flatnonzero(anchors.unique_mask(images,eligible,gates.all_real_keys))
    if arm=='coverage':
        kept=good[anchors.coverage_selection(vectors[good],anchor_ids[good],q,bank_features)]
    else:
        kept=good[anchors.farthest(vectors[good],q,gates.centers[c])]
    output={k:v[kept] for k,v in generated.items()}
    deficit=q-len(kept)
    stats.update(passed=len(good),selected_generated=len(kept),selected_count=q, fallback=deficit,
                 selected_ordinary=deficit,eligible_ordinary=len(bank_ids),probability_q10=conf_limit,
                 source_leakage=float((predicted==source).mean()) if arm=='head' else None,
                 distance_q95=float(cutoff) if np.isfinite(cutoff) else None)
    if deficit:
        taken={anchors.image_key(im) for im in output['images']}
        spare=np.array([i for i in bank_ids if anchors.image_key(pool[i]) not in taken],dtype=int)
        if len(spare)<deficit:
            save_json(dict(reason='insufficient qualified ordinary fallback',available_after_dedup=len(spare),
                           **stats),str(failure_path))
            raise ValueError(f'{args.domain} {args.arm} class {c}: passed {len(good)}, need fallback '
                             f'{deficit}, ordinary available {len(spare)}. See {failure_path}')
        picked=anchors.rng_for(args.seed,c,6).choice(spare,deficit,replace=False)
        topup=anchors.ordinary_chunk(pool,picked,c)
        output={k:np.concatenate([v,topup[k]]) for k,v in output.items()}
    return output,stats


def anchors_pool(args, train, y, data_path, paths, work, signature):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    gates,pool=None,None
    calibration={}
    if args.arm != 'i1_0.8':
        pool,pool_y=dynamics.read_xy(paths['ordinary'],'images','labels')
        gates,calibration=make_gates(args,train,y,data_path,pool,pool_y,paths['verifier'])
    part_fingerprint=digest_json(dict(signature=signature,calibration=calibration))
    anchors.lock_manifest(work/'binding.json',dict(signature=signature,calibration=calibration))
    model,cfg=diffusion.load_ema(str(paths['generator'].parent))
    need(cfg['n_classes']==len(signature['quotas']),'generator output class count differs')
    scheduler=diffusion.DDIMScheduler(**diffusion.SCHEDULE,clip_sample=True)
    scheduler.set_timesteps(50)
    batches,stats=[],{}
    for c,q in enumerate(signature['quotas']):
        if not q:
            continue
        path=work/f'class{c}.npz'
        if not path.exists():
            start=time.monotonic()
            log(f'{args.domain} {args.arm} s{args.seed} class {c}: {3*q} candidates, {q} training examples')
            data, counters=make_anchor_part(args,c,q,train,y,model,scheduler,pool,gates,
                                            work/f'class{c}_insufficient.json')
            counters['elapsed_s']=round(time.monotonic()-start,3)
            save_npz(str(path),fingerprint=part_fingerprint,class_stats=json.dumps(counters),**data)
        with np.load(path,allow_pickle=False) as z:
            need(str(z['fingerprint'])==part_fingerprint and np.array_equal(z['labels'],np.full(q,c)),
                 f'part identity or class mismatch: {path}')
            batches.append({k:z[k] for k in anchors.FIELDS})
            stats[str(c)]=json.loads(str(z['class_stats']))
    return {k:np.concatenate([part[k] for part in batches]) for k in anchors.FIELDS},stats,calibration


def run(args):
    data_path=locate(Path('data')/(args.domain+'.npz'))
    train,y=dynamics.read_xy(data_path,'train_x','train_y')
    training=(array_hash(train),array_hash(y))
    need(training==TRAIN[args.domain],f'{args.domain}: training array identity mismatch')
    paths={key:locate(sources(args.domain)[key]) for key in selected_sources(args.arm)}
    fingerprints={key:dynamics.sha_file(path) for key,path in paths.items()}
    need(all(value==EXPECTED[args.domain][key] for key,value in fingerprints.items()),
         f'source hash differs from archived input: {fingerprints}')
    quotas=QUOTAS[args.domain]
    work=args.root/'preparation'/args.domain/f's{args.seed}'/args.arm
    dest=args.root/'inputs'/args.domain/f's{args.seed}'/(args.arm+'.npz')
    receipt=dest.with_suffix('.json')
    implementation={p.name:dynamics.sha_file(p) for p in map(Path,(__file__,anchors.__file__,dynamics.__file__,
                    rules.__file__,diffusion.__file__,classifier.__file__))}
    signature=dict(domain=args.domain,arm=args.arm,seed=args.seed,quotas=quotas,candidate_multiplier=3,
                   train_x_sha256=training[0],train_y_sha256=training[1],
                   source_sha256=fingerprints,implementation_sha256=implementation)
    with anchors.locked(dest.with_suffix('.lock')):
        if not dest.exists():
            started=time.monotonic()
            if args.arm in ('ordinary_random','targeted_g3','drop_hard'):
                name='g3' if args.arm=='targeted_g3' else 'ordinary'
                pool,pool_y=dynamics.read_xy(paths[name],'images','labels')
                data,stats,details=draw_pool(args,train,y,pool,pool_y,signature,work)
            else:
                data,stats,details=anchors_pool(args,train,y,data_path,paths,work,signature)
            meta=dict(signature=signature,class_stats=stats,details=details,
                      preparation_elapsed_s=round(time.monotonic()-started,3))
            data['labels']=data['labels'].astype(np.int64,copy=False)
            need(data['images'].dtype==np.uint8 and data['images'].shape==(sum(quotas),32,32,3)
                 and np.array_equal(np.bincount(data['labels'],minlength=len(quotas)),quotas),
                 'unexpected completed pool')
            save_npz(str(dest),metadata=json.dumps(meta,sort_keys=True),**data)
        with np.load(dest,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata']))
            need(meta['signature']==signature,'completed input binding changed')
        result=dict(**signature,signature=signature,pool_sha256=dynamics.sha_file(dest),
                    class_stats=meta['class_stats'],details=dict(**meta['details'],class_stats=meta['class_stats']),
                    preparation_elapsed_s=meta['preparation_elapsed_s'])
        if receipt.exists():
            need(json.loads(receipt.read_text())==result,f'conflicting pool receipt: {receipt}')
        else:
            save_json(result,str(receipt))
    log(f"Frozen {args.domain} {args.arm} s{args.seed}: {sum(quotas)} images, {result['pool_sha256']}")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain',required=True,choices=tuple(QUOTAS))
    parser.add_argument('--arm',required=True,choices=ARMS)
    parser.add_argument('--seed',required=True,type=int,choices=BLOCKS)
    parser.add_argument('--root',type=Path,default=Path('runs/research_dec8_full'))
    run(parser.parse_args())
