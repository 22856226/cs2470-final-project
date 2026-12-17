"""Prepare the 28px DermaMNIST-C release with lesion-disjoint partitions.

    python scripts/prepare_dermamnist_c.py --download

The released NPZ follows the authors' CSV row order within each official split.
This script verifies the exact source files and each mapped label before padding.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsyn.data import DATASETS, pad32


SPLITS = ("train", "val", "test")
CODES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
BASE_URL = (
    "https://raw.githubusercontent.com/kakumarabhishek/Corrected-Skin-Image-Datasets/"
    "ac655ac5a5b93264c57d69d6d520778d915bfc89/DermaMNIST/DermaMNIST_Analysis/"
)
# These author-repository files are byte-identical to the published Zenodo files.
FILES = {
    "DermaMNIST-C.csv": (
        "CSV_files/combined_metadata_corrected-HAM10000_corrected.csv",
        "1c54bc9f483e97a9d7dbbde076a45900",
        "c27194d338986463966e1694d5b49fda933222368f04b316c702ac2e8a0d4f5c",
    ),
    "dermamnist_corrected_28.npz": (
        "NPZ_files/dermamnist_corrected_28.npz",
        "96e2862980877d45d9cacb5c25de6950",
        "c3d9cbd9008a0dcb76943d5cf38681bdc5166effc79f9e215657b859b9226aa8",
    ),
}
DEV_SEED = 620612


def verify(path, expected_md5, expected_sha256):
    data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != expected_md5 or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Published source checksum mismatch for {path}")


def acquire(raw_dir, download):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, (url_path, md5, sha256) in FILES.items():
        dest = raw_dir / name
        if dest.is_file():
            verify(dest, md5, sha256)
            continue
        if not download:
            raise FileNotFoundError(f"{dest} is missing. Use --download for the author release.")
        with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            with urllib.request.urlopen(BASE_URL + url_path, timeout=120) as source, staging.open("wb") as out:
                shutil.copyfileobj(source, out)
            verify(staging, md5, sha256)
            os.replace(staging, dest)
        finally:
            staging.unlink(missing_ok=True)


def split_development(labels, lesion_ids):
    rng = np.random.default_rng(DEV_SEED)
    tune_lesions = []
    for c in range(len(CODES)):
        groups = np.unique(lesion_ids[labels == c])
        shuffled = rng.permutation(groups)
        tune_lesions.extend(shuffled[: len(groups) // 2])
    mask = np.isin(lesion_ids, tune_lesions)
    return np.flatnonzero(mask), np.flatnonzero(~mask)


def write_atomic(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        with staging.open("wb") as f:
            write(f)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def prepare(raw_dir, out):
    with (raw_dir / "DermaMNIST-C.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Unexpected official split")
    if len({r["image_id"] for r in rows}) != len(rows) or any(not r["image_id"] for r in rows):
        raise ValueError("Repeated or missing official image ID")
    lesion_labels = {}
    for r in rows:
        if not r["lesion_id"] or lesion_labels.setdefault(r["lesion_id"], r["dx"]) != r["dx"]:
            raise ValueError("Missing lesion ID or conflicting diagnosis for one lesion")
    arrays, groups, counts = {}, {}, {}
    with np.load(raw_dir / "dermamnist_corrected_28.npz", allow_pickle=False) as release:
        for split in SPLITS:
            records = [r for r in rows if r["split"] == split]
            labels = np.asarray([CODES.index(r["dx"]) for r in records], dtype=np.int64)
            images = release[split + "_images"]
            if images.dtype != np.uint8 or images.shape != (len(records), 28, 28, 3):
                raise ValueError(f"Unexpected {split} image shape or dtype")
            if not np.array_equal(labels, release[split + "_labels"].reshape(-1)):
                raise ValueError(f"CSV-to-NPZ row/label mismatch in {split}")
            lesion_ids = np.asarray([r["lesion_id"] for r in records])
            arrays[split + "_x"], arrays[split + "_y"] = pad32(images), labels
            arrays[split + "_lesion_id"] = lesion_ids
            arrays[split + "_image_id"] = np.asarray([r["image_id"] for r in records])
            groups[split] = set(lesion_ids)
            counts[split] = np.bincount(labels, minlength=len(CODES)).tolist()
    arrays["heldout_x"] = arrays["train_x"][:0]
    arrays["heldout_y"] = arrays["train_y"][:0]
    counts["heldout"] = [0] * len(CODES)
    tune, lock = split_development(arrays["val_y"], arrays["val_lesion_id"])
    arrays["val_tune_idx"], arrays["val_lock_idx"] = tune, lock
    for name, idx in (("val_tune", tune), ("val_lock", lock)):
        groups[name] = set(arrays["val_lesion_id"][idx])
        counts[name] = np.bincount(arrays["val_y"][idx], minlength=len(CODES)).tolist()
    partitions = ("train", "val_tune", "val_lock", "test")
    pairwise = {a + "/" + b: len(groups[a] & groups[b]) for a, b in combinations(partitions, 2)}
    if any(pairwise.values()):
        raise ValueError(f"Overlapping lesion partitions: {pairwise}")
    meta = {
        "source": "dermamnist_c", "tag": out.stem, "classes": DATASETS["dermamnist"]["classes"],
        "long_tail": None, "counts": counts, "lesion_counts": {s: len(ids) for s, ids in groups.items()},
        "pairwise_lesion_overlap": pairwise,
        "development_split": {"seed": DEV_SEED, "unit": "lesion_id",
                              "rule": "Ascending class, sorted unique lesion IDs, first floor half of permutation for tuning"},
        "patient_id_available": False, "doi": "10.5281/zenodo.12739457",
        "licenses": {"images": "CC BY-NC 4.0", "metadata": "CC BY 4.0"},
        "source_checksums": {name: {"md5": md5, "sha256": sha} for name, (_, md5, sha) in FILES.items()},
        "row_mapping_source": BASE_URL + "CreateNPZfromCSV.ipynb",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(out, lambda f: np.savez_compressed(f, **arrays))
    write_atomic(out.with_suffix(".json"), lambda f: f.write((json.dumps(meta, indent=2) + "\n").encode()))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/dermamnist_c"))
    parser.add_argument("--out", type=Path, default=Path("data/dermamnist_c.npz"))
    parser.add_argument("--download", action="store_true", help="Download missing files from the authors' pinned repository")
    args = parser.parse_args()
    if args.out.suffix != ".npz":
        parser.error("--out must be an NPZ path")
    acquire(args.raw_dir, args.download)
    meta = prepare(args.raw_dir, args.out)
    print(f"Wrote {args.out} and {args.out.with_suffix('.json')}")
    for split in (*SPLITS, "val_tune", "val_lock"):
        print(f"{split}: {sum(meta['counts'][split])} images, {meta['lesion_counts'][split]} lesions")


if __name__ == "__main__":
    main()
