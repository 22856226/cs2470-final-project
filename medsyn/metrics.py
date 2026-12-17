"""Evaluation: classifier metrics per class, and quality / diversity / copying of synthetic images."""
import numpy as np
import torch
import torch.nn.functional as F
import torchvision


# ---------- classifier ----------

def _auc_binary(scores, positives):
    """Rank-based AUC with average ranks for ties."""
    n_pos = int(positives.sum())
    n_neg = len(positives) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    avg_rank = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((avg_rank[positives].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def classification(logits, y, n_classes):
    """logits: tensor (N, K); y: int array (N,). Returns plain Python numbers."""
    y = np.asarray(y)
    prob = torch.softmax(logits.float(), dim=1).numpy()
    pred = prob.argmax(1)
    recall, precision, f1, auc = [], [], [], []
    for c in range(n_classes):
        tp = int(((pred == c) & (y == c)).sum())
        r = tp / max(1, int((y == c).sum()))
        p = tp / max(1, int((pred == c).sum()))
        recall.append(r); precision.append(p)
        f1.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
        auc.append(_auc_binary(prob[:, c], y == c))
    return {
        "acc": float((pred == y).mean()),
        "balanced_acc": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "macro_auc": float(np.nanmean(auc)),
        "recall": [float(v) for v in recall],
        "precision": [float(v) for v in precision],
        "f1": [float(v) for v in f1],
        "auc": [float(v) for v in auc],    # one-vs-rest, does not depend on the decision threshold
    }


# ---------- feature space for synthetic-image metrics ----------

class FeatureNet:
    """ImageNet-pretrained ResNet-18 features (512-d), a label-free feature space."""

    def __init__(self, device):
        self.device = device
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        self.model = m.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x, batch_size=1000):
        out = []
        for i in range(0, len(x), batch_size):
            h = (x[i:i + batch_size].to(self.device) + 1) / 2
            h = F.interpolate(h, size=96, mode="bilinear", align_corners=False)
            out.append(self.model((h - self.mean) / self.std).float().cpu())
        return torch.cat(out)


# ---------- synthetic images ----------

def _cdist_min(a, b, chunk=2000):
    """For each row of a: (distance to nearest row of b, index of it)."""
    best, arg = [], []
    for i in range(0, len(a), chunk):
        d = torch.cdist(a[i:i + chunk], b)
        m, j = d.min(1)
        best.append(m); arg.append(j)
    return torch.cat(best), torch.cat(arg)


def _kth_radius(f, k):
    """Distance from every point to its k-th nearest neighbour inside the same set."""
    k = min(k, len(f) - 1)
    radii = []
    for i in range(0, len(f), 2000):
        d = torch.cdist(f[i:i + 2000], f)
        radii.append(d.kthvalue(k + 1, dim=1).values)  # +1 skips the point itself
    return torch.cat(radii)


def precision_recall(real_f, syn_f, k=5):
    """Improved precision / recall (Kynkaanniemi et al. 2019) between two feature sets.

    precision: share of synthetic images that fall inside the real manifold (quality)
    recall:    share of real images that fall inside the synthetic manifold (diversity)
    """
    if len(real_f) < 2 or len(syn_f) < 2:
        return float("nan"), float("nan")
    real_r, syn_r = _kth_radius(real_f, k), _kth_radius(syn_f, k)
    inside = lambda a, b, b_r: float(torch.cat([
        (torch.cdist(a[i:i + 2000], b) <= b_r[None, :]).any(1) for i in range(0, len(a), 2000)
    ]).float().mean())
    return inside(syn_f, real_f, real_r), inside(real_f, syn_f, syn_r)


def copy_ratio(train_f, syn_f, reference_f=None):
    """Mean distance from synthetic images to their nearest training image, divided by the
    same quantity for genuinely new real images (reference_f, e.g. held-out data).

    Around 1.0: synthetic images are as far from the training set as new real images are.
    Well below 1.0: the generator is copying training images.
    Without a reference set the ratio uses a leave-one-out distance inside the training set.
    """
    syn_d = _cdist_min(syn_f, train_f)[0].mean()
    if reference_f is not None and len(reference_f) > 0:
        ref_d = _cdist_min(reference_f, train_f)[0].mean()
    else:
        ref_d = _kth_radius(train_f, 1).mean()
    return float(syn_d / ref_d.clamp(min=1e-8))
