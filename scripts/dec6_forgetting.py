#!/usr/bin/env python3
"""Audit paired denoising-error changes against local, source-development coverage loss.

Uses only train and the preassigned tuning half of val. G2 comparisons are
retrospective. The disjoint draws are subsamples of one archived pool per
generator, not independent generator trainings.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsyn import diffusion, metrics
from medsyn.utility_proxy import array_hash
from medsyn.utils import get_device, to_float

BRANCHES = {"g1": ("gen_r1", "pool_r1"), "g2_filtered": ("gen_r2", "pool_r2"),
            "g2_unfiltered": ("gen_r2u", "pool_r2u")}
TUNING_SEED = 620612
TIMES = (200, 500, 800)
NOISE_REPEATS = 8
PROTOCOL = "dec6-forgetting-source-v1"


def file_sha(path):
    with path.open("rb") as src:
        digest = hashlib.sha256()
        for block in iter(lambda: src.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomic(path, contents, *, archive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if archive else "w"
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False) as tmp:
        name = tmp.name
        try:
            if archive:
                np.savez_compressed(tmp, **contents)
            else:
                json.dump(contents, tmp, indent=2, ensure_ascii=False, allow_nan=False)
                tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(name)
            raise
    os.replace(name, path)


def stage(path, fingerprint, build):
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["fingerprint"].item() != fingerprint:
                raise ValueError(f"Inputs changed for {path}. Use another work directory.")
            return {k: saved[k] for k in saved.files if k != "fingerprint"}
    result = build()
    write_atomic(path, dict(fingerprint=fingerprint, **result), archive=True)
    return result


def selected_real(path, cls, seed):
    with np.load(path, allow_pickle=False) as data:
        train_x = data["train_x"]
        train_y = data["train_y"].reshape(-1)
        val_y = data["val_y"].reshape(-1)
        classes = np.unique(train_y)
        if not np.array_equal(classes, np.arange(len(classes))) or cls not in classes:
            raise ValueError(f"Unknown class {cls} or non-contiguous source labels")
        anchors = np.flatnonzero(train_y == cls)
        if len(anchors) < 6:
            raise ValueError("The within-class 5-neighbour control requires at least six anchors.")
        rng = np.random.default_rng(TUNING_SEED)
        for label in classes:
            group = rng.permutation(np.flatnonzero(val_y == label))
            if label == cls:
                tune = group[:len(group) // 2]
                break
        # NPZ decompresses its member, but only pixels at these tuning indices enter any computation.
        val_tune = data["val_x"][tune]
    seen = {hashlib.sha256(x).digest() for x in train_x}
    keep = []
    for i, x in enumerate(val_tune):
        key = hashlib.sha256(x).digest()
        if key not in seen:
            keep.append(i)
            seen.add(key)
    kept = np.random.default_rng([seed, cls, 1]).permutation(keep)
    mid = len(kept) // 2
    if mid < 2:
        raise ValueError("Too few unique source tuning images for reference and measurement.")
    return dict(anchor_id=anchors, anchor_x=train_x[anchors], reference_id=tune[kept[:mid]],
                reference_x=val_tune[kept[:mid]], evaluation_id=tune[kept[mid:]],
                evaluation_x=val_tune[kept[mid:]], n_classes=len(classes), n_tune=len(tune))


@torch.inference_mode()
def denoising_probe(run_dir, real, cls, seed, device, batch):
    model, cfg = diffusion.load_ema(run_dir, device=device)
    if cfg["n_classes"] != real["n_classes"]:
        raise ValueError(f"{run_dir}: class conditional schema does not match real data")
    scheduler = DDPMScheduler(**diffusion.SCHEDULE)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("This probe compares epsilon predictions only.")
    anchors = to_float(real["anchor_x"])
    losses = np.empty((len(anchors), len(TIMES), NOISE_REPEATS), dtype=np.float32)
    for j, t in enumerate(TIMES):
        for repeat in range(NOISE_REPEATS):
            for start in range(0, len(anchors), batch):
                sl = slice(start, start + batch)
                # CPU RNG per source ID means weights, device and batch size cannot change probe noise.
                noise = []
                for ident in real["anchor_id"][sl]:
                    noise_seed = int(np.random.SeedSequence([seed, cls, int(ident), t, repeat]).generate_state(1)[0])
                    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
                    noise.append(torch.randn(anchors.shape[1:], generator=gen))
                eps = torch.stack(noise).to(device)
                tt = torch.full((len(eps),), t, dtype=torch.long, device=device)
                noisy = scheduler.add_noise(anchors[sl].to(device), eps, tt)
                pred = model(noisy, tt, class_labels=torch.full_like(tt, cls)).sample
                losses[sl, j, repeat] = (pred.float() - eps).square().mean(dim=(1, 2, 3)).cpu().numpy()
    return dict(mse=losses, timesteps=np.asarray(TIMES), anchor_id=real["anchor_id"])


def embeddings(net, x, batch):
    # Fixed independent evaluation geometry, no test-fitted whitening or diagnostic verifier.
    return F.normalize(net(to_float(x), batch_size=batch), dim=1).numpy()


def distance(a, b):
    return np.maximum(0.0, 1.0 - a @ b.T)


def source_geometry(net, real, batch):
    a, r, e = [embeddings(net, real[k], batch) for k in ("anchor_x", "reference_x", "evaluation_x")]
    d = distance(a, a)
    np.fill_diagonal(d, np.inf)
    anchor_radius = np.partition(d, 4, axis=1)[:, :5].mean(axis=1)
    ref_radius = distance(e, r).min(axis=1)
    owner = distance(e, a).argmin(axis=1)
    return dict(eval_features=e, owner=owner, reference_radius=ref_radius, anchor_radius=anchor_radius,
                anchor_id=real["anchor_id"], reference_id=real["reference_id"], evaluation_id=real["evaluation_id"])


def pool_coverage(path, branch_idx, cls, geo, net, seed, pool_n, draws, batch):
    with np.load(path, allow_pickle=False) as pool:
        y = pool["labels"].reshape(-1)
        ids = np.flatnonzero(y == cls)
        if len(ids) < pool_n * draws:
            raise ValueError(f"{path} class {cls}: {len(ids)} available, {pool_n * draws} required.")
        rng = np.random.default_rng([seed, cls, branch_idx, 2])
        sampled = rng.permutation(ids)[:pool_n * draws].reshape(draws, pool_n)
        xs = pool["images"][sampled.ravel()]
    if xs.dtype != np.uint8 or xs.shape[1:] != (32, 32, 3):
        raise ValueError(f"{path}: unexpected image representation")
    features = embeddings(net, xs, batch).reshape(draws, pool_n, -1)
    nearest = np.stack([distance(geo["eval_features"], f).min(axis=1) for f in features])
    return dict(pool_id=sampled, nearest=nearest, covered=nearest <= geo["reference_radius"][None, :])


def ranks(x):
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n + 1) / 2.0)[inv]


def corr(x, y):
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / denom) if denom > 1e-10 else None


def describe(base, current, geometry, g1_probe, g2_probe, seed):
    first, second = base["covered"], current["covered"]
    owner = geometry["owner"]
    anchor_ids = geometry["anchor_id"]
    n = len(anchor_ids)
    risk = np.bincount(owner, weights=first.sum(axis=0), minlength=n)
    lost = np.bincount(owner, weights=(first & ~second).sum(axis=0), minlength=n)
    gained = np.bincount(owner, weights=(~first & second).sum(axis=0), minlength=n)
    m1 = g1_probe["mse"].mean(axis=(1, 2)).astype(float)
    m2 = g2_probe["mse"].mean(axis=(1, 2)).astype(float)
    delta = m2 - m1
    density = geometry["anchor_radius"]
    eligible = risk > 0
    anchor_rate = np.full(n, np.nan)
    anchor_rate[eligible] = lost[eligible] / risk[eligible]
    # Fix all ranks before looking at which evaluation neighbourhoods were covered at G1.
    k = math.ceil(.2 * n)
    def top_mask(x):
        mask = np.zeros(n, dtype=bool)
        mask[np.lexsort((anchor_ids, -x))[:k]] = True
        return mask

    def group(mask):
        total = risk[mask].sum()
        return float(lost[mask].sum() / total) if total else None

    def contrast(mask):
        high, other = group(mask), group(~mask)
        return high - other if high is not None and other is not None else None

    top = top_mask(delta)
    rng = np.random.default_rng(seed)
    random_diffs = []
    for _ in range(2000):
        mask = np.zeros(n, dtype=bool)
        mask[rng.choice(n, k, replace=False)] = True
        z = contrast(mask)
        if z is not None:
            random_diffs.append(z)
    rho = partial = None
    if eligible.sum() >= 5:
        x, y = ranks(delta[eligible]), ranks(anchor_rate[eligible])
        rho = corr(x, y)
        controls = np.column_stack((np.ones(len(y)), ranks(m2[eligible]), ranks(density[eligible])))
        residual = lambda v: v - controls @ np.linalg.lstsq(controls, v, rcond=None)[0]
        partial = corr(residual(x), residual(y))

    by_anchor = []
    for i in range(n):
        by_anchor.append(dict(train_index=int(anchor_ids[i]), g1_mse=float(m1[i]), g2_mse=float(m2[i]),
                              delta_mse=float(delta[i]), mean_5nn_train_cosine_distance=float(density[i]),
                              owned_development_images=int((owner == i).sum()), at_risk=int(risk[i]),
                              lost=int(lost[i]), gained=int(gained[i]), top20=bool(top[i]),
                              replay_eligible=bool(top[i] and delta[i] > 0)))
    return dict(g1_coverage=float(first.mean()), g2_coverage=float(second.mean()),
                g1_covered_lost_each_draw=[int(v) for v in (first & ~second).sum(axis=1)],
                g1_covered_each_draw=[int(v) for v in first.sum(axis=1)],
                g2_covered_each_draw=[int(v) for v in second.sum(axis=1)],
                risk_top20_fraction=group(top), risk_other_fraction=group(~top),
                top20_loss_rate_difference=contrast(top), current_mse_top20_difference=contrast(top_mask(m2)),
                low_real_density_top20_difference=contrast(top_mask(density)),
                random_top20_assignment_reference_q025_q50_q975=(
                    np.quantile(random_diffs, [.025, .5, .975]).tolist() if random_diffs else None),
                eligible_anchor_count=int(eligible.sum()), spearman_eligible_anchors=rho,
                partial_rank_correlation_controlling_current_mse_and_sparse_real_density=partial,
                anchors=by_anchor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/pathmnist_lt100.npz")
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs/pathmnist_lt100")
    p.add_argument("--work-dir", type=Path, default=ROOT / "runs/research_dec6")
    p.add_argument("--classes", type=int, nargs="+", default=[8])
    p.add_argument("--pool-n", type=int, default=1000, help="unfiltered class images per disjoint subsample")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=620613)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    args = p.parse_args()
    if len(set(args.classes)) != len(args.classes) or min(args.draws, args.pool_n, args.batch_size) < 1 or args.seed < 0:
        p.error("supply unique classes, positive sizes and a nonnegative seed")
    device = torch.device(args.device) if args.device else get_device()
    # Use process-held flock for repeated/restarted workers. Kernel releases the lock on job death.
    import fcntl
    target = args.work_dir / "forgetting" / args.data.stem
    target.mkdir(parents=True, exist_ok=True)
    weights, pools = {}, {}
    for key, (gen, pool) in BRANCHES.items():
        weights[key] = file_sha(args.run_dir / gen / "ema.pt")
        pools[key] = file_sha(args.run_dir / (pool + ".npz"))
    if len(set(weights.values())) != 3:
        raise ValueError("G1 and the two G2 arms must be distinct EMA artifacts")
    if len(set(pools.values())) != 3:
        raise ValueError("G1 and the two G2 arms must be distinct sampled pools")
    net = metrics.FeatureNet(device)
    for cls in args.classes:
        directory = target / f"class_{cls}"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".lock").open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            real = selected_real(args.data, cls, args.seed)
            manifest = dict(protocol=PROTOCOL, script_sha=file_sha(Path(__file__)), dataset=args.data.stem,
                            cls=cls, seed=args.seed, tuning_seed=TUNING_SEED,
                            pool_per_draw=args.pool_n, draws=args.draws, timesteps=list(TIMES),
                            eps_replicates=NOISE_REPEATS, ema_sha256=weights, pool_sha256=pools,
                            feature_space="ImageNet1K-V1 ResNet18 pooled features, L2-normalized, cosine distance",
                            occupancy="nearest unfiltered same-label synthetic distance <= nearest disjoint development reference distance",
                            neighbourhood="nearest same-label training anchor in frozen evaluation feature space",
                            outcome="loss of G1 occupancy on same source tuning images, pooled over archived subsamples",
                            controls="current mean MSE; same-class 5-nearest real training cosine distance; random top 20 percent",
                            evaluation_scope="contemporaneous retrospective G1-to-G2 association, not G3 prediction; no patient IDs",
                            sampling_scope="each finite archived pool is split into disjoint uniform subsamples; comparisons share G1",
                            source_arrays={k: array_hash(v) for k, v in real.items() if isinstance(v, np.ndarray)},
                            n_tune_before_exact_dedup=real["n_tune"], device=str(device), batch_size=args.batch_size)
            fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
            manifest_file = directory / "protocol.json"
            if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
                raise ValueError(f"Protocol inputs changed in {directory}. Use a fresh --work-dir.")
            write_atomic(manifest_file, manifest)
            geo = stage(directory / "source_geometry.npz", fingerprint, lambda: source_geometry(net, real, args.batch_size))
            outputs, probes = {}, {}
            for idx, (key, (gen, pool)) in enumerate(BRANCHES.items()):
                print(f"{directory.name}: {key}", flush=True)
                probes[key] = stage(directory / f"{key}_probe.npz", fingerprint, lambda: denoising_probe(
                    args.run_dir / gen, real, cls, args.seed, device, args.batch_size))
                outputs[key] = stage(directory / f"{key}_coverage.npz", fingerprint, lambda: pool_coverage(
                    args.run_dir / (pool + ".npz"), idx, cls, geo, net, args.seed, args.pool_n, args.draws, args.batch_size))
            summary = {key: describe(outputs["g1"], outputs[key], geo, probes["g1"], probes[key], args.seed)
                       for key in ("g2_filtered", "g2_unfiltered")}
            null = None
            if args.draws > 1:
                # Apply each real G2 degradation ranking to another independent section of G1.
                # This exposes losses due solely to finite-pool sampling at the same budget.
                g1_resample = {"covered": np.roll(outputs["g1"]["covered"], 1, axis=0)}
                null = {}
                for key in summary:
                    test = describe(outputs["g1"], g1_resample, geo, probes["g1"], probes[key], args.seed)
                    null[key] = {k: test[k] for k in ("risk_top20_fraction", "risk_other_fraction",
                                  "top20_loss_rate_difference", "g1_covered_lost_each_draw",
                                  "g1_covered_each_draw")}
            write_atomic(directory / "report.json", dict(fingerprint=fingerprint, class_id=cls,
                         branches=summary, g1_to_disjoint_g1_sampling_control_by_g2_rank=null))
            print(directory / "report.json", flush=True)


if __name__ == "__main__":
    main()
