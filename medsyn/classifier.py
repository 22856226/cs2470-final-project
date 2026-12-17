"""ResNet-18 for 32x32 images: the diagnosis classifier, the verifier and the oracle.

Training modes
  plain         cross-entropy, images drawn uniformly
  oversample    cross-entropy, every class drawn equally often (class-balanced sampling)
  logit_adjust  logit-adjusted loss (Menon et al. 2021): adds log(class prior) to the logits
                during training, so the raw logits at test time are balanced

Every condition trains for the same number of optimizer steps, whatever the size of its
training set, so adding synthetic images never means "more training".
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from . import augment
from .utils import get_device, seed_all

DEFAULTS = {
    "steps": 6000,
    "batch_size": 256,
    "lr": 0.1,
    "weight_decay": 5e-4,
    "warmup": 200,
    "mode": "plain",
    "syn_weight": 1.0,   # loss weight of synthetic images (DiffuLT used 0.3)
    "colour": False,     # also perturb colour and sharpness of every training batch (augment.colour_blur)
    "seed": 0,
}


def build(n_classes):
    m = torchvision.models.resnet18(num_classes=n_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def _autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def _augment(x):
    for dim in (3, 2):
        m = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(m[:, None, None, None], x.flip(dim), x)
    i, j = torch.randint(0, 5, (2,)).tolist()
    return F.pad(x, (2, 2, 2, 2), mode="reflect")[:, :, i:i + 32, j:j + 32]


def train(x, y, n_classes, x_syn=None, y_syn=None, cfg=None):
    """x, x_syn: float tensors (N, 3, 32, 32) in [-1, 1]; y, y_syn: long tensors."""
    cfg = {**DEFAULTS, **(cfg or {})}
    device = get_device()
    seed_all(cfg["seed"])
    w = torch.ones(len(y))
    if x_syn is not None and len(y_syn) > 0:
        x, y = torch.cat([x, x_syn]), torch.cat([y, y_syn])
        w = torch.cat([w, torch.full((len(y_syn),), float(cfg["syn_weight"]))])
    x, y, w = x.to(device), y.to(device), w.to(device)
    counts = torch.bincount(y, minlength=n_classes).float()
    probs = None
    if cfg["mode"] == "oversample":
        probs = (1.0 / counts.clamp(min=1))[y]
        probs = probs / probs.sum()
    log_prior = torch.log(counts.clamp(min=1) / counts.sum()) if cfg["mode"] == "logit_adjust" else None

    model = build(n_classes).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True, weight_decay=cfg["weight_decay"])
    steps, warm = cfg["steps"], cfg["warmup"]
    lr_at = lambda s: cfg["lr"] * ((s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    model.train()
    n = len(y)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx = torch.randint(0, n, (cfg["batch_size"],), device=device) if probs is None else torch.multinomial(probs, cfg["batch_size"], replacement=True)
        xb, yb, wb = _augment(x[idx]), y[idx], w[idx]
        if cfg["colour"]:
            xb = augment.colour_blur(xb, seed=cfg["seed"] * 1_000_003 + step)
        with _autocast(device):
            logits = model(xb)
        logits = logits.float()
        if log_prior is not None:
            logits = logits + log_prior
        loss = (F.cross_entropy(logits, yb, reduction="none") * wb).sum() / wb.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, x, batch_size=2000):
    """Logits (N, K) on the CPU."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(x), batch_size):
        with _autocast(device):
            out.append(model(x[i:i + batch_size].to(device)).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def embed(model, x, batch_size=2000):
    """Penultimate (512-d) features on the CPU."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(x), batch_size):
        h = x[i:i + batch_size].to(device)
        with _autocast(device):
            h = model.maxpool(model.relu(model.bn1(model.conv1(h))))
            h = model.layer4(model.layer3(model.layer2(model.layer1(h))))
            h = torch.flatten(model.avgpool(h), 1)
        out.append(h.float().cpu())
    return torch.cat(out)
