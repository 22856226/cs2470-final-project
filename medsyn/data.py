"""MedMNIST download, long-tailed subsampling, and the on-disk dataset format.

A prepared dataset is one .npz file with uint8 images padded to 32x32:
  train_x, train_y      the (long-tailed) training set every model is allowed to see
  val_x, val_y          real validation set (tuning only)
  test_x, test_y        real test set (final numbers only)
  heldout_x, heldout_y  real training images that were removed to create the long tail
                        (empty for naturally long-tailed datasets); never used for training
                        the generator, the verifier or the diagnosis classifier -- only for
                        the upper-bound "oracle" classifier and for coverage checks
plus a sidecar <name>.json with class names and counts.
"""
import os
import urllib.request

import numpy as np

from .utils import log, save_json

ZENODO = "https://zenodo.org/records/10519652/files/{name}.npz?download=1"

DATASETS = {
    "dermamnist": {
        "classes": [
            "actinic keratoses (akiec)",
            "basal cell carcinoma (bcc)",
            "benign keratosis (bkl)",
            "dermatofibroma (df)",
            "melanoma (mel)",
            "melanocytic nevi (nv)",
            "vascular lesions (vasc)",
        ],
    },
    "pathmnist": {
        "classes": [
            "adipose",
            "background",
            "debris",
            "lymphocytes",
            "mucus",
            "smooth muscle",
            "normal colon mucosa",
            "cancer-associated stroma",
            "colorectal adenocarcinoma epithelium",
        ],
    },
}


def download(name, data_dir):
    raw_dir = os.path.join(data_dir, "raw")  # raw downloads live apart from prepared files
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, f"{name}.npz")
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    url = ZENODO.format(name=name)
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (research)"})
    tmp = path + ".part"
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    log(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    return path


def lt_counts(n_max, imbalance, n_classes):
    """Exponential long-tail profile: class i keeps n_max * (1/imbalance)^(i/(K-1)) images."""
    return [int(n_max * (1.0 / imbalance) ** (i / (n_classes - 1))) for i in range(n_classes)]


def pad32(x):
    """(N, 28, 28, C) or (N, 28, 28) uint8 -> (N, 32, 32, 3) uint8 with reflect padding."""
    if x.ndim == 3:
        x = np.repeat(x[..., None], 3, axis=-1)
    if x.shape[1] == 32:
        return x
    return np.pad(x, ((0, 0), (2, 2), (2, 2), (0, 0)), mode="reflect")


def prepare(name, data_dir, out_path, lt_n_max=None, lt_imbalance=100, class_order=None, seed=0):
    """Build the prepared .npz. With lt_n_max set, subsample the training set to a long tail.

    class_order: list of labels from most frequent to rarest (default: label 0 .. K-1).
    """
    raw = np.load(download(name, data_dir))
    k = len(DATASETS[name]["classes"])
    tr_x, tr_y = pad32(raw["train_images"]), raw["train_labels"].reshape(-1).astype(np.int64)
    va_x, va_y = pad32(raw["val_images"]), raw["val_labels"].reshape(-1).astype(np.int64)
    te_x, te_y = pad32(raw["test_images"]), raw["test_labels"].reshape(-1).astype(np.int64)

    if lt_n_max is None:
        keep = np.arange(len(tr_y))
        held = np.zeros(0, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        order = list(range(k)) if class_order is None else list(class_order)
        targets = lt_counts(lt_n_max, lt_imbalance, k)
        keep_parts, held_parts = [], []
        for rank, label in enumerate(order):
            idx = np.flatnonzero(tr_y == label)
            if len(idx) < targets[rank]:
                raise ValueError(f"class {label} has {len(idx)} images, needs {targets[rank]}")
            idx = rng.permutation(idx)
            keep_parts.append(idx[: targets[rank]])
            held_parts.append(idx[targets[rank]:])
        keep = np.sort(np.concatenate(keep_parts))
        held = np.sort(np.concatenate(held_parts))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(
        out_path,
        train_x=tr_x[keep], train_y=tr_y[keep],
        val_x=va_x, val_y=va_y, test_x=te_x, test_y=te_y,
        heldout_x=tr_x[held], heldout_y=tr_y[held],
    )
    meta = {
        "source": name,
        "tag": os.path.splitext(os.path.basename(out_path))[0],
        "classes": DATASETS[name]["classes"],
        "long_tail": None if lt_n_max is None else {"n_max": lt_n_max, "imbalance": lt_imbalance, "seed": seed,
                                                    "class_order": order},
        "counts": {
            split: np.bincount(y, minlength=k).tolist()
            for split, y in [("train", tr_y[keep]), ("val", va_y), ("test", te_y), ("heldout", tr_y[held])]
        },
    }
    save_json(meta, os.path.splitext(out_path)[0] + ".json")
    return meta


def load(path):
    d = np.load(path)
    return {key: d[key] for key in d.files}


def class_counts(y, n_classes):
    return np.bincount(np.asarray(y), minlength=n_classes)
