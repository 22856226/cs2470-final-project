"""Run one checkpointable replay step of the matched-budget two-domain trial.

Path reuses the audited chain-0 third-generation pools. DermaMNIST-C starts
with its first-generation pool and trains the paired replay arms. Work on
the lesion-safe development partition uses the published December wrapper.
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
PATH = "pathmnist_lt100"
SKIN = "dermamnist_c"
STEPS = (
    "g2-fit", "g2-pool", "weights",
    "g3-uniform-fit", "g3-uniform-pool", "uniform-input",
    "g3-targeted-fit", "g3-targeted-pool", "targeted-input",
)
# Path hashes are in path/audits/chain0_g3_{uniform,targeted}/protocol.json.
# Skin hashes identify the restored official g0 files and its verifier.
HISTORICAL = {
    "path/chain0/g3_uniform/ordinary.npz":
        "3da4b090bc91a4606c21a69e170dfb7ab9c1d13b340177132074ea1a95b801ab",
    "path/chain0/g3_targeted/ordinary.npz":
        "052916bdf2950acef9537c669fe12f1c1d0fc566cbace97bd549af0a601693f5",
    "derma_c/g1_seed0/ema.pt":
        "7ee1e47ba461bcac73de8d1231df767b3231c569c4ef69180e9f2000c2c92525",
    "derma_c/g1_seed0/ordinary.npz":
        "875dfdf16eb77ff492dab2abec3c8c74bea95327aa4d75d04c288a3232d57962",
    "unified_final/transfer_inputs/dermamnist_c/verifier_plain.pt":
        "a6559fb0dbc5c304df5b0a8f78fd6ca43bd7a165ba03cb64730bc7e72e8000ff",
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"File does not match its frozen hash: {path}")
    return path


def historical(prior, rel):
    return verify(prior / rel, HISTORICAL[rel])


def ema_ready(folder):
    receipt = json.loads((folder / "complete.json").read_text())
    if receipt["steps"] != 100_000:
        raise ValueError(f"Incomplete recursive generator at {folder}")
    verify(folder / "gen/ema.pt", receipt["ema_sha256"])
    return folder / "gen"


def pool_ready(folder):
    pool = folder / "ordinary.npz"
    receipt = json.loads((folder / "ordinary.npz.batches/complete.json").read_text())
    if receipt["count"] != 7 * 20_000:
        raise ValueError(f"Incomplete skin candidate pool at {folder}")
    return verify(pool, receipt["sha256"])


def invocation(args, chain):
    step = args.step
    data = args.data_root / f"{args.domain}.npz"
    inputs = ("uniform-input", "targeted-input")
    if args.domain == PATH and step not in inputs:
        raise ValueError("Path uses the completed chain-0 pools; only input steps apply")

    if step in inputs:
        arm = step.split("-")[0]
        if args.domain == PATH:
            pool = historical(args.prior, f"path/chain0/g3_{arm}/ordinary.npz")
        else:
            pool = pool_ready(chain / f"g3_{arm}")
        return ["dec7_comparison_inputs.py", "--domain", args.domain, "--arm",
                f"{arm}_g3", "--root", args.study, "--data", data, "--reuse-pool", pool]

    g2 = chain / "g2_uniform"
    weights = chain / "replay_weights.npz"
    if step == "weights":
        base = historical(args.prior, "derma_c/g1_seed0/ema.pt").parent
        return ["dec6_replay_weights.py", "--data", data, "--base-gen", base,
                "--current-gen", ema_ready(g2), "--out", weights, "--device", "cuda",
                "--batch-size", "64", "--seed", "620613"]
    folder = g2 if step.startswith("g2-") else chain / ("g3_" + step.split("-")[1])
    if step.endswith("-pool"):
        return ["sample_pool.py", "--gen", ema_ready(folder), "--out", folder / "ordinary.npz",
                "--per_class", "20000", "--ddim_steps", "50", "--guidance", "1",
                "--seed", "6602", "--batch_size", "2000", "--checkpoint-batches"]
    verifier = historical(args.prior, "unified_final/transfer_inputs/dermamnist_c/verifier_plain.pt")
    pool = historical(args.prior, "derma_c/g1_seed0/ordinary.npz") if folder == g2 else pool_ready(g2)
    command = ["dec6_derma_entry.py", "recursion", "--data", data, "--verifier", verifier,
               "--pool", pool, "--out", folder, "--steps", "100000", "--batch", "128",
               "--seed", "6612" if folder == g2 else "6613", "--select-seed", "620612", "--compile"]
    if step == "g3-targeted-fit":
        if not weights.is_file():
            raise FileNotFoundError(f"Compute weights first: {weights}")
        command.extend(["--weights", weights])
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--domain", choices=[PATH, SKIN], required=True)
    parser.add_argument("--study", type=Path, default=Path("runs/research_dec7"))
    parser.add_argument("--prior", type=Path, default=Path("runs/research_dec6"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    chain = args.study / "replay" / args.domain / "chain0"
    locks = chain / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{args.step}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        command = invocation(args, chain)
        argv = [sys.executable, "-u", str(SCRIPTS / command[0]), *map(str, command[1:])]
        print(json.dumps(argv), flush=True)
        # One Slurm task owns the writer, even after exec. SIGTERM closes the
        # lock and the child resumes from the protocol-checked atomic outputs.
        os.set_inheritable(lock.fileno(), True)
        os.execv(sys.executable, argv)


if __name__ == "__main__":
    main()
