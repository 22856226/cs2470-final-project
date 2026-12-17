"""How many synthetic images each class receives (experiment 2).

  proportional  follow the original long-tailed class distribution       (keeps the long tail)
  sqrt          follow the square root of the original distribution      (in between)
  uniform       the same number for every class                          (in between)
  topup         fill the smallest classes first, up to a common level;
                with a large enough budget all classes end up equal      (full balance)
"""
import numpy as np

RULES = ("proportional", "sqrt", "uniform", "topup")


def _round_to_total(x, total):
    """Largest-remainder rounding so the integer counts sum exactly to `total`."""
    base = np.floor(x).astype(int)
    short = int(total - base.sum())
    if short > 0:
        base[np.argsort(-(x - base))[:short]] += 1
    return base


def allocate(real_counts, budget, rule):
    n = np.asarray(real_counts, dtype=float)
    budget = int(budget)
    if budget <= 0:
        return np.zeros(len(n), dtype=int)
    if rule == "proportional":
        w = n
    elif rule == "sqrt":
        w = np.sqrt(n)
    elif rule == "uniform":
        w = np.ones_like(n)
    elif rule == "topup":
        # water-filling: find the level L with sum(max(0, L - n_c)) == budget
        lo, hi = n.min(), n.max() + budget
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.maximum(0, mid - n).sum() < budget:
                lo = mid
            else:
                hi = mid
        return _round_to_total(np.maximum(0, hi - n) * budget / np.maximum(0, hi - n).sum(), budget)
    else:
        raise ValueError(f"unknown allocation rule {rule!r}")
    return _round_to_total(w / w.sum() * budget, budget)


def balance_budget(real_counts):
    """Number of synthetic images needed to bring every class up to the largest one."""
    n = np.asarray(real_counts)
    return int((n.max() - n).sum())
