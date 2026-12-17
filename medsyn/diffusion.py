"""Class-conditional DDPM: model, training loop (EMA, checkpoints, resume) and DDIM sampling.

The network follows the CIFAR-10 configuration of Ho et al. 2020 (width 128 -> 35.7M
parameters). Setting n_classes=0 gives an unconditional model with the same code.
Labels are dropped with probability p_uncond during training, so classifier-free
guidance is available at sampling time (guidance=1.0 means plain conditional sampling).
"""
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel

from .utils import append_jsonl, get_device, log, save_torch, seed_all, to_uint8

DEFAULTS = {
    "n_classes": 0,          # 0 = unconditional
    "width": 128,            # base channels; 128 = the standard DDPM CIFAR-10 network
    "dropout": 0.1,
    "lr": 2e-4,
    "batch_size": 128,
    "steps": 100_000,
    "ema_decay": 0.9999,
    "p_uncond": 0.1,         # label dropout for classifier-free guidance
    "flips": "hv",           # "hv", "h" or "none" (histology / dermoscopy have no canonical orientation)
    "sampler": "instance",   # how training images are drawn: "instance", "sqrt" or "class_balanced"
    "grad_clip": 1.0,
    "ckpt_every": 5_000,
    "snapshot_every": 0,     # >0: also keep ema_step<N>.pt every N steps, to choose the training length later
    "log_every": 100,
    "seed": 0,
    "compile": False,        # torch.compile the network (NVIDIA GPUs only): about 1.7x faster on a GH200
}

SCHEDULE = dict(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02)


def build_unet(n_classes, width=128, dropout=0.1):
    return UNet2DModel(
        sample_size=32, in_channels=3, out_channels=3, layers_per_block=2,
        block_out_channels=(width, 2 * width, 2 * width, 2 * width),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        dropout=dropout,
        # one extra embedding = the "no label" token used for classifier-free guidance
        num_class_embeds=(n_classes + 1) if n_classes > 0 else None,
    )


def _autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def _sampling_probs(y, n_classes, mode):
    if n_classes == 0 or mode == "instance":
        return None
    counts = torch.bincount(y, minlength=n_classes).float()
    per_class = {"class_balanced": torch.ones(n_classes), "sqrt": counts.sqrt()}[mode]
    per_class = per_class * (counts > 0)
    return (per_class / per_class.sum())[y] / counts[y]


def _augment(x, flips):
    if "h" in flips:
        m = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(m[:, None, None, None], x.flip(3), x)
    if "v" in flips:
        m = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(m[:, None, None, None], x.flip(2), x)
    return x


def train(x, y, out_dir, cfg=None, resume=True, *, batch_indices=None, active_slots=None):
    """Train on sampled or supplied index batches. Masked slots contribute zero to the batch mean."""
    cfg = {**DEFAULTS, **(cfg or {})}
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    seed_all(cfg["seed"])
    k = cfg["n_classes"]

    unet = build_unet(k, cfg["width"], cfg["dropout"]).to(device)
    if device.type == "cuda":
        unet = unet.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
    ema = copy.deepcopy(unet).requires_grad_(False).eval()
    opt = torch.optim.Adam(unet.parameters(), lr=cfg["lr"])
    noise_sched = DDPMScheduler(**SCHEDULE)

    step = 0
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    if resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        unet.load_state_dict(ck["unet"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if cfg.get("checkpoint_rng"):
            torch.set_rng_state(ck["cpu_rng"].cpu())
            if device.type == "cuda":
                torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
        log(f"resumed from step {step}")

    x = x.to(device)
    y = y.to(device) if (y is not None and k > 0) else None
    probs = _sampling_probs(y, k, cfg["sampler"]) if y is not None else None
    n = x.shape[0]
    if batch_indices is not None:
        batch_indices = torch.as_tensor(batch_indices, dtype=torch.long, device=device)
        if (batch_indices.shape != (cfg["steps"], cfg["batch_size"]) or
                batch_indices.min().item() < 0 or batch_indices.max().item() >= n):
            raise ValueError("invalid explicit generator batch indices")
    if active_slots is not None:
        active_slots = torch.as_tensor(active_slots, dtype=torch.bool, device=device)
        if (batch_indices is None or active_slots.shape != (cfg["batch_size"],)
                or not active_slots.any().item()):
            raise ValueError("active_slots needs a valid explicit batch schedule")
    n_params = sum(p.numel() for p in unet.parameters()) / 1e6
    log(f"training generator: {n} images, {k} classes, {n_params:.1f}M params, device={device}, steps {step}->{cfg['steps']}")

    def save():
        state = {"unet": unet.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg}
        if cfg.get("checkpoint_rng"):
            state["cpu_rng"] = torch.get_rng_state()
            if device.type == "cuda":
                state["cuda_rng"] = torch.cuda.get_rng_state(device)
        save_torch(state, ckpt_path)
        save_torch({"ema": ema.state_dict(), "step": step, "cfg": cfg}, os.path.join(out_dir, "ema.pt"))

    net = unet   # what the forward pass goes through; the weights are always those of `unet`
    if cfg["compile"] and device.type == "cuda":
        net = torch.compile(unet)
        log("torch.compile is on: the first steps are slow while the network is compiled")

    unet.train()
    t0, loss_sum, loss_n = time.time(), 0.0, 0
    while step < cfg["steps"]:
        if batch_indices is not None:
            idx = batch_indices[step]
        elif probs is None:
            idx = torch.randint(0, n, (cfg["batch_size"],), device=device)
        else:
            idx = torch.multinomial(probs, cfg["batch_size"], replacement=True)
        x0 = _augment(x[idx], cfg["flips"])
        labels = None
        if y is not None:
            labels = y[idx].clone()
            labels[torch.rand(labels.shape[0], device=device) < cfg["p_uncond"]] = k  # null token
        noise = torch.randn_like(x0)
        t = torch.randint(0, SCHEDULE["num_train_timesteps"], (x0.shape[0],), device=device)
        xt = noise_sched.add_noise(x0, noise, t)
        with _autocast(device):
            try:
                pred = net(xt, t, class_labels=labels).sample
            except Exception as e:
                if net is unet:
                    raise
                log(f"torch.compile failed ({type(e).__name__}: {str(e)[:200]}); continuing without it")
                net = unet
                pred = net(xt, t, class_labels=labels).sample
        if active_slots is None:
            loss = F.mse_loss(pred.float(), noise)
        else:
            per_image = F.mse_loss(pred.float(), noise, reduction="none").mean(dim=(1, 2, 3))
            loss = (per_image * active_slots).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), cfg["grad_clip"])
        opt.step()
        step += 1

        decay = min(cfg["ema_decay"], (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), unet.parameters()):
                pe.lerp_(p, 1 - decay)

        loss_sum += loss.item(); loss_n += 1
        if step % cfg["log_every"] == 0:
            dt = time.time() - t0
            row = {"step": step, "loss": loss_sum / loss_n, "steps_per_s": loss_n / dt}
            append_jsonl(row, os.path.join(out_dir, "train_log.jsonl"))
            log(f"step {step}  loss {row['loss']:.4f}  {row['steps_per_s']:.2f} steps/s")
            t0, loss_sum, loss_n = time.time(), 0.0, 0
        if step % cfg["ckpt_every"] == 0 or step == cfg["steps"]:
            save()
        if cfg["snapshot_every"] and step % cfg["snapshot_every"] == 0:
            save_torch({"ema": ema.state_dict(), "step": step, "cfg": cfg}, os.path.join(out_dir, f"ema_step{step}.pt"))
    save()
    return ema


def load_ema(run_dir, device=None, snapshot=None):
    """Load the EMA weights saved by train(); returns (unet, cfg).

    snapshot=N loads ema_step<N>.pt instead of the latest weights.
    """
    device = device or get_device()
    name = "ema.pt" if snapshot is None else f"ema_step{snapshot}.pt"
    ck = torch.load(os.path.join(run_dir, name), map_location=device, weights_only=False)
    cfg = ck["cfg"]
    unet = build_unet(cfg["n_classes"], cfg["width"], cfg["dropout"]).to(device)
    unet.load_state_dict(ck["ema"])
    if device.type == "cuda":
        unet = unet.to(memory_format=torch.channels_last)
    return unet.eval(), cfg


@torch.no_grad()
def sample(unet, n_classes, labels=None, n=None, ddim_steps=50, guidance=1.0, batch_size=1000, seed=0, progress=True,
           noise_generator=None):
    """Generate one image per entry of `labels` (int array), or `n` images when the model is
    unconditional. Returns uint8 (N, 32, 32, 3).

    guidance=1.0 is plain conditional sampling (one network call per step); values above 1
    use classifier-free guidance and trade diversity for fidelity.
    """
    device = next(unet.parameters()).device
    sched = DDIMScheduler(**SCHEDULE, clip_sample=True)
    sched.set_timesteps(ddim_steps)
    g = noise_generator if noise_generator is not None else torch.Generator().manual_seed(seed)
    labels = None if (labels is None or n_classes == 0) else torch.as_tensor(np.asarray(labels), dtype=torch.long)
    total = len(labels) if labels is not None else int(n)
    out = []
    for start in range(0, total, batch_size):
        b = min(batch_size, total - start)
        x = torch.randn((b, 3, 32, 32), generator=g).to(device)
        lab = labels[start:start + b].to(device) if labels is not None else None
        for t in sched.timesteps:
            tt = torch.full((b,), int(t), device=device, dtype=torch.long)
            with _autocast(device):
                eps = unet(x, tt, class_labels=lab).sample
                if lab is not None and guidance != 1.0:
                    eps_u = unet(x, tt, class_labels=torch.full_like(lab, n_classes)).sample
                    eps = eps_u + guidance * (eps - eps_u)
            x = sched.step(eps.float(), t, x, eta=0.0).prev_sample
        out.append(to_uint8(x))
        if progress:
            log(f"sampled {start + b}/{total}")
    return np.concatenate(out)
