"""Which synthetic images are kept (experiment 3).

Filtering never changes how many images a class receives -- that is decided by the
allocation rule. A filter generates more candidates than needed and keeps the best ones,
so its strictness is the keep ratio = kept / candidates.

  none       keep the first m images of the class pool (an unfiltered random sample)
  global     the same keep ratio for every class
  classwise  strict for large classes, lenient for small ones: the keep ratio moves from
             ratio_head (largest class) to ratio_tail (smallest class) on a log-count scale
"""
import math

import numpy as np

RULES = ("none", "global", "classwise")


def keep_ratios(real_counts, rule, keep_ratio=0.5, ratio_head=0.25, ratio_tail=1.0):
    n = np.asarray(real_counts, dtype=float)
    if rule == "none":
        return np.ones(len(n))
    if rule == "global":
        return np.full(len(n), keep_ratio)
    if rule == "classwise":
        lo, hi = math.log(n.min()), math.log(n.max())
        pos = (np.log(n) - lo) / max(1e-9, hi - lo)  # 0 = smallest class, 1 = largest
        return ratio_tail + (ratio_head - ratio_tail) * pos
    raise ValueError(f"unknown selection rule {rule!r}")


def select(scores_by_class, targets, real_counts, rule, **kw):
    """scores_by_class[c]: scores of class c's pool, in generation order (higher = better).

    Returns {c: indices into class c's pool}. Raises if a pool is too small.
    """
    ratios = keep_ratios(real_counts, rule, **kw)
    chosen = {}
    for c, m in enumerate(targets):
        m = int(m)
        if m == 0:
            chosen[c] = np.zeros(0, dtype=int)
            continue
        n_cand = int(math.ceil(m / ratios[c]))
        if n_cand > len(scores_by_class[c]):
            raise ValueError(f"class {c}: needs {n_cand} candidates but the pool has {len(scores_by_class[c])}; "
                             f"sample a larger pool or lower the budget")
        if rule == "none":
            chosen[c] = np.arange(m)
        else:
            cand = np.asarray(scores_by_class[c][:n_cand])
            chosen[c] = np.sort(np.argsort(-cand, kind="stable")[:m])
    return chosen
