"""Prepare equal-dose image pools for the December 7 two-domain comparison.

Run from the repository root. Input preparation reads training images and, for
original verifier gates, only the fixed development half of validation.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import dec6_anchors as anchors
import dec6_dynamics as dynamics
import dec6_dynamics_rules as rules
from medsyn import classifier, diffusion
from medsyn.utility_proxy import array_hash
from medsyn.utils import get_device, log, save_json, save_npz

PATH = "pathmnist_lt100"
SKIN = "dermamnist_c"
REPLAY = ("targeted_g3", "uniform_g3")
DRAW = ("ordinary_random", "drop_hard", *REPLAY)
ARCHIVED_ANCHORS = {
    "head_0.9": ("path_h2t_9", "8b28468bb7db0e3d5188c0a6115758ecd661741db84b9d25181e84e69483ab11"),
    "tail_0.9": ("path_h2t_9", "c3a021ede22b67a223a907dcb52b8407d1fe85ae75546d27f6d93aab7e711940"),
    "coverage_0.4": ("path_cover_pairs", "287c7a0f28293bab20ba33c59c89e419ec8eb8eaf6065355966c529452f22d17"),
    "coverage_random_0.4": ("path_cover_pairs", "69d01138aba5b703a9672bff2d1984afd624c147bdeb991da1a7ed88e8e1b1ea"),
    "i1_0.8": ("path_full_r1", "500f699a2d676a1b2f2f7a32c5ab12c4539b2a55b9fd7dd87bd8ec2b350711dc"),
}
CEILING = 500
DEC6 = Path("runs/research_dec6")


def locate(path):
    if path.is_file():
        return path
    raise FileNotFoundError(path)


def selected_pool(args, signature):
    replay = args.arm in REPLAY
    work = args.root/"preparation"/args.domain/(args.arm if replay else "shared_ordinary")
    opt = SimpleNamespace(data=args.data, out_dir=work, pool=args.pool, seed=0, rule="random",
                          quota_ceiling=CEILING, smoke=False, threshold_set="none", eval_batch=512)
    if args.arm == "drop_hard":
        opt.rule = "drop_hard"
        dynamics.run_probe(opt)
    rules.select(opt)
    with np.load(work/"candidates.npz", allow_pickle=False) as candidates, \
            np.load(rules.selection_path(opt), allow_pickle=False) as selection:
        indices = selection["indices"]
        metadata = json.loads(str(selection["metadata"]))
        if metadata["source"]["quotas"] != signature["quotas"]:
            raise ValueError("candidate selection has the wrong class doses")
        images, labels = candidates["images"][indices], selection["labels"]
        if not np.array_equal(candidates["labels"][indices], labels):
            raise ValueError("selected labels mismatch")
        return {"images":images, "labels":labels, "pool_id":selection["pool_ids"]}, metadata


def archived_pool(args, source, expected_hash, train, labels, quotas):
    if dynamics.sha_file(source) != expected_hash:
        raise ValueError(f"Path anchor pool does not match its December 6 reference: {source}")
    protocol = json.loads((source.parent.parent/"protocol.json").read_text())
    if (protocol["train_x_sha256"] != anchors.array_digest(train) or
            protocol["train_y_sha256"] != anchors.array_digest(labels) or
            protocol["generator_sha256"] != dynamics.sha_file(args.gen/"ema.pt")):
        raise ValueError("archived anchor pool belongs to different training data or parent")
    if args.arm != "i1_0.8" and (protocol["verifier_sha256"] != dynamics.sha_file(args.verifier) or
                                protocol["ordinary_pool_sha256"] != dynamics.sha_file(args.pool)):
        raise ValueError("archived anchor gates or ordinary pool binding changed")
    with np.load(source, allow_pickle=False) as z:
        y = z["labels"]
        counts = np.bincount(y, minlength=len(quotas))
        if args.arm == "i1_0.8":
            # Anchors cycle in training-index order. Prefix preserves the identical
            # anchor and noise sequences used in direct generation at the smaller dose.
            if np.any(counts < quotas):
                raise ValueError("old same-class pool too small")
            idx = np.concatenate([np.flatnonzero(y == c)[:n] for c,n in enumerate(quotas)])
        else:
            if not np.array_equal(counts, quotas):
                raise ValueError("archived gate comparison has different doses")
            idx = np.arange(len(y))
        selected = {k:z[k][idx] for k in anchors.FIELDS}
        stats = json.loads(str(z["class_stats"]))
    return selected, dict(mode="verified archived class prefix" if args.arm == "i1_0.8" else "verified archived exact dose",
                          source_sha256=expected_hash, source_class_stats=stats)


def anchored_pool(args, signature, train, labels, quotas):
    historical, expected_hash = ARCHIVED_ANCHORS[args.arm]
    if args.domain == PATH:
        try:
            archived = locate(DEC6/"anchors"/historical/"pools"/(args.arm+".npz"))
        except FileNotFoundError:
            archived = None
        if archived is not None:
            return archived_pool(args, archived, expected_hash, train, labels, quotas)
    work = args.root/"preparation"/args.domain/args.arm
    arm, strength = args.arm.rsplit("_", 1)
    params = SimpleNamespace(sample_seed=0, batch_size=256, balance_level=CEILING,
                             coverage_per_anchor=100, transfer_per_anchor=20)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pool, pool_y, gates = None, None, None
    calibration = {}
    if arm in anchors.RECURSIVE:
        pool, pool_y = dynamics.read_xy(args.pool, "images", "labels")
        with np.load(args.data, allow_pickle=False) as z:
            val_y = z["val_y"].reshape(-1)
        tune, _ = anchors.split_source(val_y)
        val = anchors.source_images(args.data, tune)
        model = classifier.build(len(quotas)).to(get_device())
        model.load_state_dict(torch.load(args.verifier, map_location=get_device(), weights_only=True))
        gates = anchors.Gates(model.eval(), train, labels, val, val_y[tune], pool, pool_y)
        calibration = dict(validation_tune_x=array_hash(val), validation_tune_y=array_hash(val_y[tune]),
                           validation_tune_indices=array_hash(tune))
    anchors.lock_manifest(work/"protocol.json", dict(**signature, calibration=calibration))
    unet, config = diffusion.load_ema(str(args.gen))
    if config["n_classes"] != len(quotas):
        raise ValueError("parent generator class count mismatch")
    scheduler = diffusion.DDIMScheduler(**diffusion.SCHEDULE, clip_sample=True)
    scheduler.set_timesteps(50)
    result = anchors.complete_pool(work, args.arm, arm, float(strength), quotas, params,
                                  (train, labels, pool, pool_y), gates, unet, scheduler)
    with np.load(result, allow_pickle=False) as z:
        return {k:z[k] for k in anchors.FIELDS}, dict(mode="generated", calibration=calibration,
                                                       class_stats=json.loads(str(z["class_stats"])))


def run(args):
    args.data = args.data or locate(Path("data")/(args.domain+".npz"))
    gdir = Path("runs/pathmnist_lt100/gen_r1") if args.domain == PATH else DEC6/"derma_c/g1_seed0"
    ordinary = Path("runs/pathmnist_lt100/pool_r1.npz") if args.domain == PATH else gdir/"ordinary.npz"
    verifier = (Path("runs/pathmnist_lt100/exp/verifier_plain.pt") if args.domain == PATH else
                DEC6/"unified_final/transfer_inputs"/args.domain/"verifier_plain.pt")
    if args.arm in REPLAY:
        if args.reuse_pool is None:
            raise ValueError("G3 arms require --reuse-pool pointing to their full generated pool")
        args.pool = args.reuse_pool
    elif args.reuse_pool is not None:
        raise ValueError("--reuse-pool supports only the two G3 arms")
    elif args.arm != "i1_0.8":
        args.pool = args.pool or locate(ordinary)
    if args.arm not in DRAW:
        args.gen = args.gen or locate(gdir/"ema.pt").parent
        if args.arm != "i1_0.8":
            args.verifier = args.verifier or locate(verifier)
    with np.load(args.data, allow_pickle=False) as z:
        train, labels = z["train_x"], z["train_y"].reshape(-1)
    counts = np.bincount(labels)
    quotas = np.maximum(0, CEILING-counts)
    expected = {PATH:[5000,2811,1581,889,500,281,158,88,50], SKIN:[273,448,944,102,1021,5309,118]}[args.domain]
    if counts.tolist()!=expected:
        raise ValueError(f"unexpected class counts for {args.domain}: {counts}")
    signature = dict(version=1, domain=args.domain, arm=args.arm, ceiling=CEILING, quotas=quotas.tolist(),
                     train_x_sha256=array_hash(train), train_y_sha256=array_hash(labels.astype(np.int64)),
                     parent_sha256=anchors.digest(args.gen/"ema.pt") if args.gen else None,
                     pool_input_sha256=anchors.digest(args.pool), verifier_sha256=anchors.digest(args.verifier))
    dest = args.root/"inputs"/args.domain/(args.arm+".npz")
    receipt = dest.with_suffix(".json")
    with anchors.locked(dest.with_suffix(".lock")):
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                info = json.loads(str(z["metadata"]))
                if info["signature"] != signature:
                    raise ValueError(f"incompatible frozen output: {dest}")
        else:
            if args.arm in DRAW:
                selected, details = selected_pool(args, signature)
            else:
                selected, details = anchored_pool(args, signature, train, labels, quotas)
            selected["labels"] = np.asarray(selected["labels"], dtype=np.int64)
            if (not np.array_equal(np.bincount(selected["labels"], minlength=len(quotas)), quotas)
                or selected["images"].shape != (sum(quotas),32,32,3) or selected["images"].dtype!=np.uint8):
                raise ValueError("pool output fails frozen size/type/label check")
            info = dict(signature=signature, details=details)
            save_npz(str(dest), metadata=json.dumps(info, sort_keys=True), **selected)
        result = dict(**signature, pool_sha256=dynamics.sha_file(dest), details=info["details"])
        if receipt.exists() and json.loads(receipt.read_text())!=result:
            raise ValueError("pool receipt conflicts with validated artifact")
        save_json(result, str(receipt))
    log(f"Frozen {args.domain} {args.arm} pool: {sum(quotas)} images, {result['pool_sha256']}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=[PATH,SKIN])
    parser.add_argument("--arm", required=True, choices=[*DRAW,*ARCHIVED_ANCHORS])
    parser.add_argument("--root", type=Path, default=Path("runs/research_dec7"))
    for flag in ("data","gen","pool","verifier","reuse-pool"):
        parser.add_argument("--"+flag, type=Path)
    run(parser.parse_args())
