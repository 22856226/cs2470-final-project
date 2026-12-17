"""Run a frozen December entry point with the published Derma-C lesion partition.

    python scripts/dec6_derma_entry.py anchors --data data/dermamnist_c.npz ...
    python scripts/dec6_derma_entry.py recursion --data data/dermamnist_c.npz ...
    python scripts/dec6_derma_entry.py dynamics train --data data/dermamnist_c.npz ...

The Path entry points and their implementation fingerprints remain intact.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsyn.utility_proxy import array_hash
from dec6_dynamics import exclusive


PARTITION = {
    'val_y': 'b8d0455065c4a4116d26aa5ede8b6156e4c9d36bd8a1ad5240df8dc599364483',
    'val_lesion_id': '4db5ecf6975e9670879231ad80d1d43ad5a3bec8003057bc2f023a3bff7d6f31',
    'val_tune_idx': '1d6601cd9d80e110a682e1d584b5124a66a482e00d9fad5eedfcad6d9a4230f6',
    'val_lock_idx': '7e54501a5681979ff03b939cfe90bfb690bcef14379458e2409aeb2a3b67f74b',
}


def partitions(path):
    with np.load(path, allow_pickle=False) as data:
        fields = {k: data[k] for k in PARTITION}
    if any(array_hash(v) != PARTITION[k] for k, v in fields.items()):
        raise ValueError('Dataset does not have the audited DermaMNIST-C lesion partition')
    labels, lesions = fields['val_y'], fields['val_lesion_id']
    tune, lock = fields['val_tune_idx'], fields['val_lock_idx']
    if not np.array_equal(np.sort(np.r_[tune, lock]), np.arange(len(labels))):
        raise ValueError('Validation rows do not form a partition')
    if np.intersect1d(lesions[tune], lesions[lock]).size:
        raise ValueError('Validation lesion occurs in both partitions')
    return labels, tune, lock


def install_partition(command, data):
    labels, tune, lock = partitions(data)

    def split(y):
        if not np.array_equal(y, labels):
            raise ValueError('The entry point supplied different validation labels')
        return tune.copy(), lock.copy()

    target = importlib.import_module('dec6_' + command)
    if command == 'anchors':
        target.split_source = split
    elif command == 'recursion':
        target.tune_ids = lambda y: split(y)[0]
    else:
        import dec6_dynamics_rules
        dec6_dynamics_rules.val_parts = split
    return target


def bind(folder, command, target):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / 'derma_partition.lock'
    dest = folder / 'derma_partition.json'
    implementation = [Path(__file__), Path(target.__file__)]
    if command == 'dynamics':
        implementation.append(Path(__file__).with_name('dec6_dynamics_rules.py'))
    value = dict(dataset='DermaMNIST-C 28', unit='lesion_id', split_seed=620612, hashes=PARTITION,
                 entry=command, implementation={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                for p in implementation})
    with exclusive(lock):
        if dest.exists():
            if json.loads(dest.read_text()) != value:
                raise ValueError(f'Conflicting lesion split binding at {dest}')
            return
        if any(p != lock for p in folder.iterdir()):
            raise ValueError(f'Unbound output already contains artifacts: {folder}')
        with tempfile.NamedTemporaryFile('w', dir=folder, delete=False) as temp:
            json.dump(value, temp, indent=2)
            temp.write('\n')
        os.replace(temp.name, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('command', choices=('anchors', 'recursion', 'dynamics'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--out-dir', type=Path)
    args, _ = parser.parse_known_args()
    folder = args.out_dir if args.command == 'dynamics' else args.out
    if folder is None:
        parser.error('Provide the output path expected by the selected entry point')
    target = install_partition(args.command, args.data)
    bind(folder, args.command, target)
    sys.argv = [target.__file__, *sys.argv[2:]]
    (target.cli if args.command == 'dynamics' else target.main)()


if __name__ == '__main__':
    main()
