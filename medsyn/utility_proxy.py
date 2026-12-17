"""Stable hashes for frozen dataset and pool arrays."""
import hashlib
import json

import numpy as np


def array_hash(array):
    """SHA-256 of dtype, shape and C-order bytes, independent of NPZ compression."""
    header = json.dumps([array.dtype.str, list(array.shape)], separators=(",", ":"))
    digest = hashlib.sha256(header.encode("ascii") + b"\n")
    digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()
