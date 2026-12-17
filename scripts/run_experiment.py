"""Run the allocation, checkpoint, and recursive-generation ablations.

Completed conditions are appended to results.jsonl, allowing a stopped run to resume.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medsyn import data, experiment  # noqa: E402
from medsyn.utils import load_json, log  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--pool", required=True, help="synthetic pool from the round-1 generator")
    p.add_argument("--out", required=True)
    p.add_argument("--exp", nargs="+", default=["exp1"], choices=["exp1", "exp2", "exp4"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--clf_steps", type=int, default=6000)
    p.add_argument("--budgets", nargs="+", type=float, default=[0.5, 1, 2, 4],
                   help="exp2: synthetic images as a multiple of the real training set")
    p.add_argument("--alloc", default="topup", help="exp4: allocation rule used for the recursive-generation comparison")
    p.add_argument("--budget_mult", type=float, default=2.0, help="exp4: budget used for the recursive-generation comparison")
    p.add_argument("--select", default="classwise", help="exp4: selection rule for the recursive-generation comparison")
    p.add_argument("--score", default="conf", help="exp4: score for the recursive-generation comparison")
    p.add_argument("--keep_ratio", type=float, default=0.5)
    p.add_argument("--pool2", default=None, help="exp4: pool from the controlled round-2 generator")
    p.add_argument("--pool3", default=None, help="exp4: pool from the uncontrolled round-2 generator")
    p.add_argument("--conds", nargs="+", default=None, help="only run conditions whose name contains one of these")
    p.add_argument("--jobs", type=int, default=int(os.environ.get("EXP_JOBS", "1")),
                   help="worker processes sharing the GPU (default 1, or $EXP_JOBS)")
    p.add_argument("--shard", default=None, help=argparse.SUPPRESS)   # "i/n", set for worker processes
    a = p.parse_args()

    meta = load_json(os.path.splitext(a.data)[0] + ".json")
    shard = tuple(int(v) for v in a.shard.split("/")) if a.shard else None
    ctx = experiment.Context(data.load(a.data), meta, a.out, a.clf_steps, shard=shard, only=a.conds)
    if shard is None:
        log(f"{ctx.dataset}: train counts {ctx.counts.tolist()}, tail classes {ctx.tail}")
    ctx.add_pool("r1", a.pool)
    extra_pools = [(name, path) for name, path in (("r2", a.pool2), ("r2u", a.pool3)) if path and "exp4" in a.exp]
    for name, path in extra_pools:
        ctx.add_pool(name, path)

    if shard is None and a.jobs > 1:
        # Parent: finish the shared preparations once, then let the workers split the conditions.
        experiment.merge_shards(a.out)
        experiment.prepare(ctx, a.exp, ["r1"] + [name for name, _ in extra_pools], a.select, a.score)
        del ctx
        log(f"starting {a.jobs} worker processes")
        workers = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--shard", f"{i}/{a.jobs}"])
                   for i in range(a.jobs)]
        codes = [w.wait() for w in workers]
        experiment.merge_shards(a.out)
        log(f"results in {os.path.join(a.out, 'results.jsonl')}")
        sys.exit(max(codes))

    if "exp1" in a.exp:
        experiment.exp1(ctx, "r1", a.seeds)
    if "exp2" in a.exp:
        experiment.exp2(ctx, "r1", a.seeds, a.budgets)
    if "exp4" in a.exp:
        pools = {"D1_round1": "r1"}
        if a.pool2:
            pools["D2_round2_filtered"] = "r2"
        if a.pool3:
            pools["D3_round2_unfiltered"] = "r2u"
        experiment.exp4(ctx, pools, a.seeds, a.alloc, a.budget_mult, a.select, a.score, a.keep_ratio)
    if shard is None:
        experiment.merge_shards(a.out)   # leftovers of an earlier run that used worker processes
    log(f"results in {ctx.results_path}")


if __name__ == "__main__":
    main()
