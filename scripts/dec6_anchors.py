"""Generate fixed-budget real-anchor DDIM variants and compare independent classifiers on source validation.

I1 uses round-robin same-class anchors without filtering. Coverage and head-to-tail use the
recursive proposal's verifier gates and their respective paired controls. Pools can be passed
to train_generator.py --extra. Real anchor IDs are zero-based indices in the prepared train_x.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsyn import allocate, classifier, diffusion, metrics
from medsyn.utils import get_device, log, save_json, save_npz, to_float, to_uint8

RECURSIVE = {"coverage", "coverage_random", "head", "tail"}
FIELDS = ("images", "labels", "anchor_id", "source_class", "noise_seed", "strength", "t_start", "pool_id")


def digest(path):
    if path is None:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def lock_manifest(path, expected):
    with locked(path.with_suffix(".lock")):
        if path.exists():
            if json.loads(path.read_text()) != expected:
                raise ValueError(f"{path} has different inputs or options; use a separate output directory")
        else:
            save_json(expected, str(path))


def rng_for(seed, cls, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, cls, stream]))


def strength_value(value):
    if value == "mix":
        return value
    number = float(value)
    if not 0 < number <= 1:
        raise ValueError("strength must be in (0, 1] or mix")
    return number


@torch.no_grad()
def denoise(unet, scheduler, real, anchor_ids, label, strengths, noise_seeds, batch_size):
    """Deterministic DDIM on the original 50-step grid; one independent CPU noise draw per slot."""
    device = next(unet.parameters()).device
    grid = np.asarray(scheduler.timesteps.cpu(), dtype=int)
    nodes = np.abs(strengths[:, None] * scheduler.config.num_train_timesteps - grid).argmin(axis=1)
    images = np.empty((len(nodes), 32, 32, 3), dtype=np.uint8)
    for pos in np.unique(nodes):
        for pure in (False, True):
            ids = np.flatnonzero((nodes == pos) & ((strengths == 1) == pure))
            for start in range(0, len(ids), batch_size):
                idx = ids[start:start + batch_size]
                epsilon = torch.stack([torch.randn((3, 32, 32), generator=torch.Generator().manual_seed(int(s)))
                                       for s in noise_seeds[idx]]).to(device)
                labels = torch.full((len(idx),), label, dtype=torch.long, device=device)
                x = epsilon
                if not pure:
                    t = torch.full_like(labels, int(grid[pos]))
                    x = scheduler.add_noise(to_float(real[anchor_ids[idx]]).to(device), epsilon, t)
                for ts in scheduler.timesteps[pos:]:
                    tt = torch.full_like(labels, int(ts))
                    with diffusion._autocast(device):
                        pred = unet(x, tt, class_labels=labels).sample
                    x = scheduler.step(pred.float(), ts, x, eta=0.0).prev_sample
                images[idx] = to_uint8(x)
    return images, grid[nodes]


def cpu_vectors(model, images):
    chunks = []
    for start in range(0, len(images), 1000):
        features = classifier.embed(model, to_float(images[start:start + 1000]))
        chunks.append(F.normalize(features, dim=1).numpy())
    return np.concatenate(chunks)


def probabilities(model, images):
    chunks = []
    for start in range(0, len(images), 1000):
        chunks.append(classifier.predict(model, to_float(images[start:start + 1000])).softmax(1).numpy())
    return np.concatenate(chunks)


def nearest(query, reference, k=5, exclude_self=False):
    """Return k nearest cosine distances. The self mode assumes identically ordered matrices."""
    if len(reference) < k + int(exclude_self):
        raise ValueError("insufficient references for calibrated k-nearest distances")
    values = []
    for start in range(0, len(query), 256):
        dist = 1 - query[start:start + 256] @ reference.T
        if exclude_self:
            local = np.arange(len(dist))
            dist[local, start + local] = np.inf
        values.append(np.sort(np.partition(dist, k - 1, axis=1)[:, :k], axis=1))
    return np.concatenate(values)


def vector_center(features):
    center = features.mean(axis=0)
    return center / max(np.linalg.norm(center), 1e-12)


def farthest(features, count, center):
    if not count:
        return np.zeros(0, dtype=int)
    selected = []
    priority = features @ center
    distances = np.full(len(features), np.inf)
    for _ in range(min(count, len(features))):
        choice = int(np.argmax(priority))
        selected.append(choice)
        distances = np.minimum(distances, 1 - features @ features[choice])
        distances[selected] = -np.inf
        priority = distances
    return np.asarray(selected, dtype=np.int64)


def image_key(x):
    return hashlib.blake2b(x.tobytes(), digest_size=16).digest()


def unique_mask(images, accepted, forbidden):
    seen = set(forbidden)
    keep = accepted.copy()
    for i in np.flatnonzero(accepted):
        key = image_key(images[i])
        if key in seen:
            keep[i] = False
        else:
            seen.add(key)
    return keep


class Gates:
    def __init__(self, model, train, y, val, val_y, pool, pool_y):
        self.model, self.train, self.y = model, train, y
        self.pool, self.pool_y = pool, pool_y
        self.train_f = cpu_vectors(model, train)
        self.val_probs, self.val_y = probabilities(model, val), val_y
        self.centers = np.stack([vector_center(self.train_f[y == c]) for c in range(y.max() + 1)])
        self.all_real_keys = {image_key(image) for image in train}
        self.cache = {}

    def for_class(self, c):
        if c not in self.cache:
            real_ids = np.flatnonzero(self.y == c)
            real_f = self.train_f[real_ids]
            # The protocol excludes the distance criterion entirely below six real samples.
            radii = nearest(real_f, real_f, 5, True) if len(real_f) >= 6 else None
            dist_limit = float(np.quantile(radii.mean(axis=1), .95)) if radii is not None else np.inf
            conf_limit = float(np.quantile(self.val_probs[self.val_y == c, c], .10))
            pool_ids = np.flatnonzero(self.pool_y == c)
            if len(pool_ids) == 0:
                raise ValueError(f"empty ordinary pool for class {c}")
            imgs = self.pool[pool_ids]
            pf = cpu_vectors(self.model, imgs)
            probs = probabilities(self.model, imgs)
            good = (probs.argmax(axis=1) == c) & (probs[:, c] >= conf_limit)
            if radii is not None:
                good &= nearest(pf, real_f).mean(axis=1) <= dist_limit
            good = unique_mask(imgs, good, self.all_real_keys)
            self.cache[c] = (real_ids, real_f, radii, dist_limit, conf_limit, pool_ids[good], pf[good])
        return self.cache[c]


def anchor_schedule(arm, c, count, args, y, gates):
    real_ids = np.flatnonzero(y == c)
    if arm == "i1":
        return np.resize(real_ids, count), c
    if arm == "noise":
        return np.full(count, -1, dtype=int), -1
    real_ids, real_f, _, _, _, ordinary_ids, ordinary_f = gates.for_class(c)
    if arm in ("coverage", "coverage_random"):
        if len(ordinary_ids) < 5:
            raise ValueError(f"class {c}: fewer than 5 ordinary candidates passed the gates")
        n = int(np.ceil(.2 * len(real_ids)))
        if arm == "coverage":
            gap = nearest(real_f, ordinary_f).mean(axis=1)
            chosen = real_ids[np.argsort(-gap, kind="stable")[:n]]
        else:
            chosen = rng_for(args.sample_seed, c, 4).choice(real_ids, size=n, replace=False)
        return np.repeat(chosen, args.coverage_per_anchor), c
    heads = np.flatnonzero(np.bincount(y) >= args.balance_level)
    if arm == "head" and not len(heads):
        raise ValueError("need a head class with at least --balance-level real examples")
    src = int(heads[np.argmax(gates.centers[heads] @ gates.centers[c])]) if arm == "head" else c
    available = np.flatnonzero(y == src)
    n = min(50, len(real_ids))
    if len(available) < n:
        raise ValueError("insufficient distinct head anchors")
    selection = farthest(gates.train_f[available], n, gates.centers[src])
    return np.repeat(available[selection], args.transfer_per_anchor), src


def coverage_selection(features, groups, wanted, ordinary):
    """Round-robin anchor quotas, then redistribute; maximize distance to pool and earlier selections."""
    if not len(features):
        return np.zeros(0, dtype=int)
    priority = nearest(features, ordinary, k=1).ravel()
    group_ids = np.unique(groups)
    group_rows = [np.flatnonzero(groups == anchor) for anchor in group_ids]
    picks = []
    while len(picks) < min(wanted, len(features)):
        for rows in group_rows:
            if len(picks) == wanted:
                break
            pos = rows[np.argmax(priority[rows])]
            if not np.isfinite(priority[pos]):
                continue
            picks.append(pos)
            priority = np.minimum(priority, 1 - features @ features[pos])
            priority[pos] = -np.inf
    return np.asarray(picks, dtype=int)


def ordinary_chunk(images, ids, c):
    n = len(ids)
    return dict(images=images[ids], labels=np.full(n, c), anchor_id=np.full(n, -1),
                source_class=np.full(n, -1), noise_seed=np.full(n, -1), strength=np.ones(n),
                t_start=np.full(n, -1), pool_id=ids.astype(int))


def build_class(arm, strength, c, dose, args, train, y, pool, pool_y, gates, unet, scheduler):
    if arm == "noise" and pool is not None:
        choices = rng_for(args.sample_seed, c, 5).choice(np.flatnonzero(pool_y == c), dose, replace=False)
        return ordinary_chunk(pool, choices, c), {"sampled_from_ordinary_pool": dose}
    anchor_ids, src = anchor_schedule(arm, c, dose, args, y, gates)
    n = len(anchor_ids)
    strengths = (rng_for(args.sample_seed, c, 2).choice([.2, .4, .6, .8], n) if strength == "mix"
                 else np.full(n, float(strength)))
    seeds = rng_for(args.sample_seed, c, 1).integers(0, 2**63-1, n, dtype=np.int64)
    images, nodes = denoise(unet, scheduler, train, anchor_ids, c, strengths, seeds, args.batch_size)
    data = dict(images=images, labels=np.full(n, c), anchor_id=np.where(strengths == 1, -1, anchor_ids),
                source_class=np.where(strengths == 1, -1, src), noise_seed=seeds, strength=strengths,
                t_start=nodes, pool_id=np.full(n, -1))
    if arm not in RECURSIVE:
        return data, {"generated": n}
    real_ids, real_f, radii, cutoff, conf, fallback_ids, ordinary_f = gates.for_class(c)
    vec = cpu_vectors(gates.model, images)
    probs = probabilities(gates.model, images)
    predicted = probs.argmax(axis=1)
    keep = (predicted == c) & (probs[:, c] >= conf)
    if radii is not None:
        keep &= nearest(vec, real_f).mean(axis=1) <= cutoff
        if arm.startswith("coverage"):
            location = np.searchsorted(real_ids, anchor_ids)
            own_distance = 1 - (vec * real_f[location]).sum(axis=1)
            keep &= own_distance <= radii[location, -1]
    good = np.flatnonzero(unique_mask(images, keep, gates.all_real_keys))
    if arm.startswith("coverage"):
        chosen = good[coverage_selection(vec[good], anchor_ids[good], dose, ordinary_f)]
    else:
        chosen = good[farthest(vec[good], dose, gates.centers[c])]
    output = {k: v[chosen] for k, v in data.items()}
    deficit = dose - len(chosen)
    if deficit:
        picked_keys = {image_key(im) for im in images[chosen]}
        available = [i for i in fallback_ids if image_key(pool[i]) not in picked_keys]
        if len(available) < deficit:
            raise ValueError(f"class {c}: need {deficit} eligible ordinary fallback images, found {len(available)}; "
                             "expand the common pool for all arms before retrying")
        ids = rng_for(args.sample_seed, c, 6).choice(available, size=deficit, replace=False)
        fallback = ordinary_chunk(pool, ids, c)
        output = {k: np.concatenate((v, fallback[k])) for k, v in output.items()}
    summary = {"source_class": src, "target_class": c, "generated": n, "passed": len(good),
               "eligible_ordinary": len(fallback_ids), "selected_generated": len(chosen), "fallback": deficit,
               "anchor_ids": np.unique(anchor_ids).tolist(), "probability_q10": conf,
               "distance_q95": cutoff if np.isfinite(cutoff) else None,
               "source_leakage": float(np.mean(predicted == src)) if arm == "head" else None}
    return output, summary


def array_digest(array):
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(np.asarray(array.shape, dtype="<i8").tobytes())
    h.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return h.hexdigest()


def source_images(path, rows):
    """Read only nominated image rows. Seeking across a deflated member may decode skipped bytes internally."""
    with zipfile.ZipFile(path) as archive, archive.open("val_x.npy") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError(f"unsupported NPZ image header version {version}")
        if fortran or dtype != np.uint8 or shape[1:] != (32, 32, 3):
            raise ValueError("expected C contiguous uint8 32x32 RGB validation images")
        offset = handle.tell()
        stride = int(np.prod(shape[1:]))
        out = np.empty((len(rows), *shape[1:]), dtype=dtype)
        groups = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(rows) != 1) + 1)
        for group in groups:
            if len(group):
                first = rows[group[0]]
                handle.seek(offset + int(first) * stride)
                out[group[0]:group[-1] + 1] = np.frombuffer(handle.read(len(group)*stride), dtype=dtype).reshape(-1, *shape[1:])
        return out


def split_source(y):
    rng = np.random.default_rng(620612)
    tune, hold = [], []
    for c in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == c))
        n = len(indices) // 2
        if n == 0:
            raise ValueError(f"source validation has fewer than 2 examples for class {c}")
        tune.extend(indices[:n]); hold.extend(indices[n:])
    return np.sort(tune), np.sort(hold)


def pools_for(args, arm):
    if arm == "i1":
        return [(f"i1_{s:g}" if s != "mix" else "i1_mix", s) for s in args.strengths]
    if arm in RECURSIVE:
        s = args.coverage_strength if arm.startswith("coverage") else args.transfer_strength
        return [(f"{arm}_{s:g}", s)]
    return [(arm, 1.0)]


def complete_pool(folder, tag, arm, strength, counts, args, arrays, gates, unet, scheduler):
    dest = folder / "pools" / f"{tag}.npz"
    with locked(dest.with_suffix(".lock")):
        if dest.exists():
            return dest
        train, y, pool, pool_y = arrays
        parts = []
        stats = {}
        for c, dose in enumerate(counts):
            if not dose:
                continue
            part = folder / "parts" / tag / f"class{c}.npz"
            if not part.exists():
                log(f"{tag} generating {dose} selected images for class {c}")
                tick = time.monotonic()
                if arm == "copy":
                    ids = np.resize(np.flatnonzero(y == c), dose)
                    data = dict(images=train[ids], labels=np.full(dose, c), anchor_id=ids,
                                source_class=np.full(dose, c), noise_seed=np.full(dose, -1),
                                strength=np.zeros(dose), t_start=np.full(dose, -1), pool_id=np.full(dose, -1))
                    summary = {"copied": int(dose)}
                else:
                    data, summary = build_class(arm, strength, c, int(dose), args, train, y, pool,
                                                pool_y, gates, unet, scheduler)
                summary["elapsed_s"] = time.monotonic() - tick
                save_npz(str(part), summary=np.array(json.dumps(summary)), **data)
            with np.load(part, allow_pickle=False) as f:
                if len(f["labels"]) != dose or np.any(f["labels"] != c):
                    raise ValueError(f"invalid dose in {part}")
                parts.append({k: f[k] for k in FIELDS})
                stats[str(c)] = json.loads(str(f["summary"]))
        whole = {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}
        save_npz(str(dest), class_stats=np.array(json.dumps(stats)), **whole)
        return dest


def fit_one(path, tag, pool_hash, seed, cfg, manifest_id, eval_hash, x, y, x_syn, y_syn, ev_x, ev_y, n_classes, tail):
    with locked(path.with_suffix(".lock")):
        expected = {"condition": tag, "seed": seed, "protocol_sha256": manifest_id, "pool_sha256": pool_hash,
                    "classifier": cfg, "endpoint": path.parent.name, "evaluation_images_sha256": eval_hash}
        if path.exists():
            existing = json.loads(path.read_text())
            if any(existing.get(k) != value for k, value in expected.items()):
                raise ValueError(f"stored result settings differ: {path}")
            return
        started = time.monotonic()
        model = classifier.train(x, y, n_classes, x_syn=x_syn, y_syn=y_syn, cfg=cfg)
        scores = metrics.classification(classifier.predict(model, ev_x), ev_y, n_classes)
        scores["tail_recall"] = float(np.mean(np.asarray(scores["recall"])[tail]))
        scores["tail_f1"] = float(np.mean(np.asarray(scores["f1"])[tail]))
        save_json(dict(expected, n_real=len(y), n_syn=len(y_syn) if y_syn is not None else 0,
                       evaluation=scores, time_s=time.monotonic() - started), str(path))
        log(f"{tag} seed={seed} {path.parent.name} BA={scores['balanced_acc']:.5f}")


def run(args):
    if any(arm in RECURSIVE for arm in args.arms) and (args.pool is None or args.verifier is None):
        raise ValueError("coverage/head and their controls require --pool and frozen --verifier")
    if args.endpoint == "lock" and (args.generate_only or not (args.out / "protocol.json").is_file()):
        raise ValueError("lock evaluation requires an existing development run; run tune first")
    with np.load(args.data, allow_pickle=False) as f:
        train, y, val_y = f["train_x"], f["train_y"].reshape(-1), f["val_y"].reshape(-1)
        tune_ids, hold_ids = split_source(val_y)
        ids = tune_ids if args.endpoint == "tune" else hold_ids
    calibration_images = source_images(args.data, tune_ids)
    counts = np.bincount(y)
    k = len(counts)
    if train.shape[1:] != (32, 32, 3) or train.dtype != np.uint8 or np.any(counts == 0):
        raise ValueError("expected uint8 RGB 32x32 train data and contiguous nonempty integer classes")
    classes = list(range(k)) if args.classes is None else sorted(set(args.classes))
    if not classes or min(classes) < 0 or max(classes) >= k:
        raise ValueError("unsupported class ids")
    target_mask = np.isin(np.arange(k), classes)
    all_dose = allocate.allocate(counts, int(args.budget_mult * len(y)), "topup")
    recursive_dose = np.maximum(0, args.balance_level - counts)
    if args.amount is not None:
        all_dose = np.full(k, args.amount)
        recursive_dose = np.where(recursive_dose > 0, args.amount, 0)
    all_dose[~target_mask] = 0
    recursive_dose[~target_mask] = 0
    weights = args.gen / "ema.pt"
    protocol_path = args.out / "protocol.json"
    protocol = dict(version=2, dataset=args.data.stem, train_x_sha256=array_digest(train),
                    train_y_sha256=array_digest(y), val_y_sha256=array_digest(val_y),
                    tune_images_sha256=array_digest(calibration_images),
                    generator_sha256=digest(weights), ordinary_pool_sha256=digest(args.pool),
                    verifier_sha256=digest(args.verifier), sample_seed=args.sample_seed,
                    classes=classes, i1_doses=all_dose.tolist(), recursive_doses=recursive_dose.tolist(),
                    split_seed=620612, tune_indices_sha256=hashlib.sha256(tune_ids.astype("<i8").tobytes()).hexdigest(),
                    hold_indices_sha256=hashlib.sha256(hold_ids.astype("<i8").tobytes()).hexdigest(),
                    calibration="source tune only; per-class q10",
                    batch_size=args.batch_size, ddim_steps=args.ddim_steps,
                    balance_level=args.balance_level, coverage_per_anchor=args.coverage_per_anchor,
                    transfer_per_anchor=args.transfer_per_anchor, classifier_steps=args.steps,
                    implementation={Path(p).name: digest(Path(p)) for p in
                                    (__file__, diffusion.__file__, classifier.__file__, allocate.__file__, metrics.__file__)})
    if args.endpoint == "lock":
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("lock endpoint requires the unchanged development protocol")
        proposal = {"protocol_sha256":digest(protocol_path),
                    "conditions":[tag for arm in args.arms for tag, _ in pools_for(args, arm)],
                    "seeds":args.seeds}
        for tag in proposal["conditions"]:
            for seed in args.seeds:
                if not (args.out / "results" / "tune" / f"{tag}_s{seed}.json").is_file():
                    raise ValueError(f"condition/seed was not assessed in development: {tag}, {seed}")
        lock_manifest(args.out / "lock_nomination.json", proposal)
        evaluation_images = source_images(args.data, hold_ids)
    else:
        lock_manifest(protocol_path, protocol)
        evaluation_images = calibration_images
    eval_hash = array_digest(evaluation_images)
    manifest_id = digest(protocol_path)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pool = pool_y = model = scheduler = gates = None
    train_x, train_y = to_float(train), torch.from_numpy(y.astype(np.int64))
    ev_x = to_float(evaluation_images)
    tail = np.argsort(counts, kind="stable")[:3]
    for arm in args.arms:
        for tag, strength in pools_for(args, arm):
            dest = None
            if arm not in ("real", "real_aug", "real_la"):
                dest = args.out / "pools" / f"{tag}.npz"
                if args.endpoint == "lock" and not dest.is_file():
                    raise ValueError(f"nominated pool does not exist: {dest}")
                if not dest.exists():
                    if args.pool and pool is None and (arm == "noise" or arm in RECURSIVE):
                        with np.load(args.pool, allow_pickle=False) as f:
                            pool, pool_y = f["images"], f["labels"].reshape(-1)
                    if arm in RECURSIVE and gates is None:
                        verifier = classifier.build(k).to(get_device())
                        verifier.load_state_dict(torch.load(args.verifier, map_location=get_device(), weights_only=True))
                        gates = Gates(verifier.eval(), train, y, calibration_images, val_y[tune_ids], pool, pool_y)
                    if model is None and (arm == "i1" or arm in RECURSIVE or (arm == "noise" and pool is None)):
                        model, config = diffusion.load_ema(str(args.gen))
                        if config["n_classes"] != k:
                            raise ValueError("generator class count does not match train data")
                        scheduler = diffusion.DDIMScheduler(**diffusion.SCHEDULE, clip_sample=True)
                        scheduler.set_timesteps(args.ddim_steps)
                    doses = recursive_dose if arm in RECURSIVE else all_dose
                    if not doses.sum():
                        raise ValueError(f"no eligible classes for {arm}")
                    dest = complete_pool(args.out, tag, arm, strength, doses, args,
                                         (train, y, pool, pool_y), gates, model, scheduler)
            if args.generate_only:
                continue
            hash_value = digest(dest)
            x_syn = y_syn = None
            if dest:
                with np.load(dest, allow_pickle=False) as f:
                    x_syn, y_syn = to_float(f["images"]), torch.from_numpy(f["labels"].astype(np.int64))
            for seed in args.seeds:
                cfg = dict(steps=args.steps, seed=seed, mode="logit_adjust" if arm == "real_la" else "plain",
                           colour=arm == "real_aug")
                path = args.out / "results" / args.endpoint / f"{tag}_s{seed}.json"
                fit_one(path, tag, hash_value, seed, cfg, manifest_id, eval_hash, train_x, train_y, x_syn, y_syn,
                        ev_x, val_y[ids], k, tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "gen", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--pool", type=Path, help="ordinary class-conditional pool generated by --gen")
    parser.add_argument("--verifier", type=Path, help="frozen real-only plain ResNet-18 state dict")
    parser.add_argument("--arms", nargs="+", choices=["real", "real_aug", "real_la", "copy", "noise", "i1",
                                                      "coverage", "coverage_random", "head", "tail"],
                        default=["noise", "i1"])
    parser.add_argument("--strengths", nargs="+", type=strength_value, default=[.2, .4, .6, .8, "mix"])
    parser.add_argument("--coverage-strength", type=float, default=.4)
    parser.add_argument("--transfer-strength", type=float, default=.7)
    parser.add_argument("--coverage-per-anchor", type=int, default=100)
    parser.add_argument("--transfer-per-anchor", type=int, default=20)
    parser.add_argument("--classes", nargs="+", type=int)
    parser.add_argument("--amount", type=int, help="override the dose per eligible class for a pilot")
    parser.add_argument("--budget-mult", type=float, default=2.0)
    parser.add_argument("--balance-level", type=int, default=500)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--endpoint", choices=["tune", "lock"], default="tune")
    args = parser.parse_args()
    if (min(args.batch_size, args.steps, args.transfer_per_anchor, args.coverage_per_anchor, args.balance_level) <= 0
            or args.sample_seed < 0 or min(args.seeds) < 0 or not 1 <= args.ddim_steps <= 1000
            or args.budget_mult <= 0 or (args.amount is not None and args.amount <= 0)
            or not 0 < args.transfer_strength < 1 or not 0 < args.coverage_strength < 1):
        parser.error("strengths, doses, schedule and seeds must be valid")
    run(args)


if __name__ == "__main__":
    main()
