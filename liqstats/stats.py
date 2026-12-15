"""Random-number seeding, resampling and the correlation and AUC statistics.

SEEDING. Every interval and permutation p-value is computed from its own
random generator, created from a fixed seed, so every number is reproducible
and none depends on what else is computed or in which order. Most generators
are seeded by `rng_for(key...)`, a hash of the name of the quantity they
estimate. A few use a fixed integer seed and are noted where they are used.

INTERVALS over pooled soundings are 95 % percentile intervals from a cluster
bootstrap that resamples whole earthquakes with replacement (2,000 draws);
within a single earthquake, soundings are resampled instead.
"""
import hashlib

import numpy as np
from scipy.stats import permutation_test, rankdata, spearmanr

N_BOOT = 2000
N_PERM = 99999


def rng_for(*key):
    """A generator seeded from `key`: the same key always gives the same draws."""
    h = hashlib.blake2b("|".join(str(k) for k in key).encode("utf-8"),
                        digest_size=8, person=b"j1-step3").digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


def clusters(groups):
    """Row positions of each earthquake: (sorted names, {name: positions})."""
    groups = np.asarray(groups)
    keys = np.unique(groups)
    return keys, {k: np.flatnonzero(groups == k) for k in keys}


def cluster_draw(keys, pos, rng):
    """One cluster-bootstrap resample: row positions of earthquakes drawn with
    replacement (the resample's size varies with the earthquakes drawn)."""
    drawn = keys[rng.integers(0, len(keys), len(keys))]
    return np.concatenate([pos[k] for k in drawn])


def percentile_ci(draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ── correlation ─────────────────────────────────────────────────────────────

def _corr_along(x, y, axis=-1):
    xc = x - x.mean(axis=axis, keepdims=True)
    yc = y - y.mean(axis=axis, keepdims=True)
    return ((xc * yc).sum(axis=axis)
            / np.sqrt((xc ** 2).sum(axis=axis) * (yc ** 2).sum(axis=axis)))


def perm_corr_p(x, y, rng, rank=False):
    """Two-sided permutation p-value for zero correlation (99,999 random
    re-pairings); Spearman's rho if `rank`, else Pearson's r."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if rank:
        x, y = rankdata(x), rankdata(y)
    return float(permutation_test((x, y), _corr_along, vectorized=True,
                                  permutation_type="pairings",
                                  n_resamples=N_PERM, batch=500,
                                  random_state=rng).pvalue)


def cluster_corr_ci(x, y, groups, rng, spearman=False):
    """95 % cluster-bootstrap interval of a pooled correlation coefficient.

    Draws in which either variable is constant are skipped.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    keys, pos = clusters(groups)
    blocks = [pos[k] for k in keys]
    draws = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(blocks), size=len(blocks))
        idx = np.concatenate([blocks[k] for k in pick])
        xb, yb = x[idx], y[idx]
        if np.unique(xb).size < 2 or np.unique(yb).size < 2:
            continue
        draws.append(spearmanr(xb, yb).statistic if spearman
                     else np.corrcoef(xb, yb)[0, 1])
    assert len(draws) >= 100
    return percentile_ci(draws)


# ── rank discrimination ─────────────────────────────────────────────────────

def auc(y, s):
    """Area under the ROC curve by the rank (Mann-Whitney) identity."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    r = rankdata(s)
    return (r[pos].sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)


def auc_cluster_ci(y, s, groups, rng):
    """AUC with its cluster-bootstrap interval over earthquakes."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    keys, pos = clusters(groups)
    draws = []
    for _ in range(N_BOOT):
        idx = cluster_draw(keys, pos, rng)
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(auc(y[idx], s[idx]))
    return (auc(y, s), *percentile_ci(draws))


def auc_row_ci(y, s, rng):
    """AUC within one earthquake, with a sounding-bootstrap interval."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    draws = []
    for _ in range(N_BOOT):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        draws.append(auc(y[j], s[j]))
    return (auc(y, s), *percentile_ci(draws))
