"""Shared machinery for the early ablations: verifiers, pool scores, one training condition.

Results go to <out>/results.jsonl. When the work is split over several worker processes
(scripts/run_experiment.py --jobs N), worker i of n takes every n-th condition, writes to
results_s<i>of<n>.jsonl, and the parent merges those files back into results.jsonl.
"""
import glob
import os
import time

import numpy as np
import torch

from . import allocate, classifier, metrics, selection
from .utils import append_jsonl, file_lock, get_device, log, read_jsonl, save_npz, save_torch, to_float


def merge_shards(out_dir):
    """Fold results_s*.jsonl (written by worker processes) into results.jsonl."""
    main = os.path.join(out_dir, "results.jsonl")
    seen = {(r["exp"], r["cond"], r["seed"]) for r in read_jsonl(main)}
    for path in sorted(glob.glob(os.path.join(out_dir, "results_s*.jsonl"))):
        for r in read_jsonl(path):
            key = (r["exp"], r["cond"], r["seed"])
            if key not in seen:
                append_jsonl(r, main)
                seen.add(key)
        os.remove(path)


class Context:
    """Everything a condition needs: data, pool(s), verifiers, cached scores."""

    def __init__(self, data, meta, out_dir, clf_steps, shard=None, only=None):
        """shard=(i, n): this process runs every n-th condition, starting with the i-th.
        only: list of substrings; conditions whose name contains none of them are skipped."""
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.shard, self.only, self._n_cond = shard, only, 0
        self.classes = meta["classes"]
        self.k = len(self.classes)
        self.dataset = meta.get("tag") or (
            meta["source"] + ("" if not meta.get("long_tail") else f"_lt{int(meta['long_tail']['imbalance'])}"))
        self.x_tr, self.y_tr = to_float(data["train_x"]), torch.from_numpy(data["train_y"]).long()
        self.x_va, self.y_va = to_float(data["val_x"]), data["val_y"]
        self.x_te, self.y_te = to_float(data["test_x"]), data["test_y"]
        self.held_x, self.held_y = data["heldout_x"], data["heldout_y"]
        self.counts = np.bincount(data["train_y"], minlength=self.k)
        self.tail = np.argsort(self.counts, kind="stable")[:3].tolist()   # the three rarest classes
        self.head = int(np.argmax(self.counts))
        self.clf_steps = clf_steps
        self.results_path = os.path.join(out_dir, "results.jsonl" if shard is None else f"results_s{shard[0]}of{shard[1]}.jsonl")
        self._done = set()
        for path in [os.path.join(out_dir, "results.jsonl")] + glob.glob(os.path.join(out_dir, "results_s*.jsonl")):
            self._done |= {(r["exp"], r["cond"], r["seed"]) for r in read_jsonl(path)}
        self._verifiers = {}
        self.pools = {}

    # ----- pools -----
    def add_pool(self, name, path):
        d = np.load(path)
        images, labels = d["images"], d["labels"]
        self.pools[name] = {"path": path, "x": [images[labels == c] for c in range(self.k)], "scores": {}}
        log(f"pool {name}: {len(labels)} images, per class {[len(v) for v in self.pools[name]['x']]}")

    # ----- verifiers -----
    def verifier(self, mode="plain"):
        """Verifier = a classifier trained only on the real long-tailed training set."""
        if mode not in self._verifiers:
            path = os.path.join(self.out_dir, f"verifier_{mode}.pt")
            with file_lock(path + ".lock"):      # another job may be training the same verifier right now
                model = classifier.build(self.k).to(get_device())
                if os.path.exists(path):
                    model.load_state_dict(torch.load(path, map_location=get_device()))
                    model.eval()
                else:
                    log(f"training verifier ({mode})")
                    model = classifier.train(self.x_tr, self.y_tr, self.k, cfg={"mode": mode, "steps": self.clf_steps, "seed": 0})
                    save_torch(model.state_dict(), path)
            self._verifiers[mode] = model
        return self._verifiers[mode]

    def scores(self, pool, kind):
        """Per-class score arrays for a pool (higher = better), cached on disk.

        conf      probability the plain verifier gives to the image's intended class
        conf_la   the same, from the long-tail-corrected (logit-adjusted) verifier
        featdist  minus the distance to the nearest real image of the same class, in the
                  plain verifier's feature space
        """
        p = self.pools[pool]
        if kind in p["scores"]:
            return p["scores"][kind]
        if kind not in ("conf", "conf_la", "featdist"):
            raise ValueError(kind)
        cache = os.path.join(self.out_dir, f"scores_{pool}_{kind}.npz")
        with file_lock(cache + ".lock"):
            if os.path.exists(cache):
                z = np.load(cache)
                p["scores"][kind] = [z[str(c)] for c in range(self.k)]
                return p["scores"][kind]
            log(f"scoring pool {pool} ({kind})")
            out = []
            if kind in ("conf", "conf_la"):
                v = self.verifier("plain" if kind == "conf" else "logit_adjust")
                for c in range(self.k):
                    prob = torch.softmax(classifier.predict(v, to_float(p["x"][c])), 1)
                    out.append(prob[:, c].numpy())
            else:
                v = self.verifier("plain")
                real_f = classifier.embed(v, self.x_tr)
                for c in range(self.k):
                    syn_f = classifier.embed(v, to_float(p["x"][c]))
                    out.append(-metrics._cdist_min(syn_f, real_f[self.y_tr == c])[0].numpy())
            save_npz(cache, **{str(c): s for c, s in enumerate(out)})
        p["scores"][kind] = out
        return out

    # ----- building a synthetic training set -----
    def synthetic_set(self, pool, targets, rule="none", score="conf", **kw):
        p = self.pools[pool]
        scores = self.scores(pool, score) if rule != "none" else [np.zeros(len(x)) for x in p["x"]]
        chosen = selection.select(scores, targets, self.counts, rule, **kw)
        xs = [p["x"][c][idx] for c, idx in chosen.items() if len(idx)]
        ys = [np.full(len(idx), c, dtype=np.int64) for c, idx in chosen.items() if len(idx)]
        if not xs:
            return None, None
        return to_float(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))

    # ----- one condition -----
    def done(self, exp, cond, seed):
        return (exp, cond, seed) in self._done

    def todo(self, exp, cond, seeds):
        """The seeds of this condition this process still has to run. Empty when the condition belongs
        to another worker, is filtered out, or is finished; callers then skip building its training set."""
        k = self._n_cond
        self._n_cond += 1
        if self.shard is not None and k % self.shard[1] != self.shard[0]:
            return []
        if self.only and not any(s in cond for s in self.only):
            return []
        return [s for s in seeds if not self.done(exp, cond, s)]

    def run(self, exp, cond, seeds, mode="plain", x_syn=None, y_syn=None, x_real=None, y_real=None, info=None, colour=False):
        """Train one diagnosis classifier per seed and append its metrics to the results file."""
        x_real = self.x_tr if x_real is None else x_real
        y_real = self.y_tr if y_real is None else y_real
        for seed in seeds:
            if self.done(exp, cond, seed):
                continue
            t0 = time.time()
            model = classifier.train(x_real, y_real, self.k, x_syn, y_syn,
                                     cfg={"mode": mode, "steps": self.clf_steps, "seed": seed, "colour": colour})
            row = {"dataset": self.dataset, "exp": exp, "cond": cond, "seed": seed, "clf_mode": mode, "clf_colour": bool(colour),
                   "n_real": int(len(y_real)),
                   "n_syn": np.bincount(y_syn.numpy(), minlength=self.k).tolist() if y_syn is not None else [0] * self.k,
                   **(info or {})}
            for split, x, y in (("val", self.x_va, self.y_va), ("test", self.x_te, self.y_te)):
                m = metrics.classification(classifier.predict(model, x), y, self.k)
                m["tail_recall"] = float(np.mean([m["recall"][c] for c in self.tail]))
                m["head_recall"] = m["recall"][self.head]
                row[split] = m
            row["time_s"] = round(time.time() - t0, 1)
            append_jsonl(row, self.results_path)
            self._done.add((exp, cond, seed))
            log(f"{exp}/{cond} seed {seed}: test balanced_acc {row['test']['balanced_acc']:.3f}  "
                f"tail_recall {row['test']['tail_recall']:.3f}  acc {row['test']['acc']:.3f}  ({row['time_s']}s)")
            del model


# ---------- the four experiments ----------

def exp1(ctx, pool, seeds):
    """Compare real-only training and filling all classes to the largest class count."""
    cond = "A0_real_plain"
    ctx.run("exp1", cond, ctx.todo("exp1", cond, seeds))
    todo = ctx.todo("exp1", "A3_real_plus_synthetic_balanced", seeds)
    if todo:
        budget = allocate.balance_budget(ctx.counts)
        targets = allocate.allocate(ctx.counts, budget, "topup")
        x_syn, y_syn = ctx.synthetic_set(pool, targets, "none")
        ctx.run("exp1", "A3_real_plus_synthetic_balanced", todo, x_syn=x_syn, y_syn=y_syn,
                info={"alloc": "topup", "budget": budget, "select": "none"})

def exp2(ctx, pool, seeds, budgets):
    """Which class distribution should the synthetic images follow, and how many are useful?"""
    n_real = int(ctx.counts.sum())
    for rule in allocate.RULES:
        for mult in budgets:
            cond = f"B_{rule}_x{mult:g}"
            todo = ctx.todo("exp2", cond, seeds)
            if not todo:
                continue
            budget = int(round(mult * n_real))
            targets = allocate.allocate(ctx.counts, budget, rule)
            x_syn, y_syn = ctx.synthetic_set(pool, targets, "none")
            ctx.run("exp2", cond, todo, x_syn=x_syn, y_syn=y_syn,
                    info={"alloc": rule, "budget": budget, "budget_mult": mult, "select": "none"})


def exp4(ctx, pools, seeds, alloc, budget_mult, rule, score, keep_ratio):
    """Does a controlled second round of generation help? pools: {"D1_round1": name, ...}."""
    budget = int(round(budget_mult * ctx.counts.sum()))
    targets = allocate.allocate(ctx.counts, budget, alloc)
    for cond, pool in pools.items():
        todo = ctx.todo("exp4", cond, seeds)
        if not todo:
            continue
        x_syn, y_syn = ctx.synthetic_set(pool, targets, rule, score, keep_ratio=keep_ratio)
        ctx.run("exp4", cond, todo, x_syn=x_syn, y_syn=y_syn,
                info={"alloc": alloc, "budget": budget, "budget_mult": budget_mult, "select": rule, "score": score, "pool": pool})


def prepare(ctx, exps, pools, select, score):
    """Score the recursive-generation pools before workers share their caches."""
    if "exp4" in exps and select != "none":
        for pool in pools:
            ctx.scores(pool, score)
