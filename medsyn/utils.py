"""Small helpers shared by every script: device, seeding, JSON I/O, logging."""
import json
import os
import random
import time

import numpy as np
import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def append_jsonl(row, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lead = ""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            lead = "" if f.read(1) == b"\n" else "\n"   # previous writer was cut off mid-line
    with open(path, "a") as f:
        f.write(lead + json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    """Rows of a .jsonl file. A last line cut off by a killed job is ignored."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def save_npz(path, **arrays):
    """np.savez_compressed that never leaves a half-written file behind (jobs get killed at their time limit)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_torch(obj, path):
    """torch.save through a temporary file, for the same reason."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


class file_lock:
    """Cross-process lock based on an atomic mkdir, for work that several jobs might start at once
    (training the verifier, scoring a pool). A lock older than `stale` seconds is taken over."""

    def __init__(self, path, stale=3600, poll=5):
        self.path, self.stale, self.poll = path, stale, poll

    def __enter__(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        while True:
            try:
                os.mkdir(self.path)
                return self
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.path) > self.stale:
                        os.rmdir(self.path)
                        continue
                except OSError:
                    continue
                time.sleep(self.poll)

    def __exit__(self, *exc):
        try:
            os.rmdir(self.path)
        except OSError:
            pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_float(x_uint8):
    """uint8 images (N, H, W, C) -> float tensor (N, C, H, W) in [-1, 1]."""
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).float()
    return (x / 127.5 - 1.0).permute(0, 3, 1, 2).contiguous()


def to_uint8(x_float):
    """float tensor (N, C, H, W) in [-1, 1] -> uint8 array (N, H, W, C)."""
    x = ((x_float.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()
