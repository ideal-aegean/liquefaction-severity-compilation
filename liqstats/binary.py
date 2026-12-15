"""Fragility curves and thresholds for the binary manifestation outcome.

A1  lognormal fragility  P = Phi((ln I - ln theta) / beta), fitted by maximum
    likelihood on the soundings with I > 0; threshold = median theta.
A2  probit on the raw index  P = Phi(b0 + b1 I), fitted on all soundings;
    threshold = the 50 % crossing -b0 / b1, which exists only if b1 > 0.

Both take observation weights; pooled fits weight every earthquake equally
(`data.event_weights`), per-earthquake fits are unweighted.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.metrics import roc_curve

from .data import event_weights
from .stats import N_BOOT, clusters, cluster_draw, percentile_ci

MIN_N_FRAGILITY = 20   # A1 needs >= 20 non-zero soundings with both outcomes
LOG_BETA_MAX = 4.0     # a fit reaching beta = e^4 has diverged (flat curve)
MIN_DRAWS = 50         # fewest usable bootstrap draws for an interval


def _fragility_mle(x_ln, y, w):
    """Nelder-Mead MLE of (ln theta, ln beta). Returns (lam, log_beta, diverged).

    On subsets where the likelihood keeps rising as the curve flattens, the
    search runs into a wall at LOG_BETA_MAX and the fit is flagged as diverged.
    """
    def nll(params):
        lam, log_beta = params
        if not np.isfinite(log_beta) or log_beta > LOG_BETA_MAX:
            return 1e12 + 1e6 * (log_beta - LOG_BETA_MAX
                                 if np.isfinite(log_beta) else 1.0)
        p = norm.cdf((x_ln - lam) / np.exp(log_beta))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p)))

    lam0 = x_ln[y == 1].mean() if (y == 1).any() else x_ln.mean()
    beta0 = max(x_ln.std(), 0.3)
    res = minimize(nll, [lam0, np.log(beta0)], method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 5000})
    lam, log_beta = res.x
    diverged = (not np.isfinite(log_beta)) or log_beta >= LOG_BETA_MAX - 1e-3
    return lam, log_beta, diverged


def fit_fragility(x_ln, y, w=None):
    """A1 on x_ln = ln I: (theta, beta), or (nan, nan) if the fit diverged."""
    w = np.ones_like(y) if w is None else w
    lam, log_beta, diverged = _fragility_mle(x_ln, y, w)
    if diverged:
        return np.nan, np.nan
    with np.errstate(over="ignore"):
        theta, beta = float(np.exp(lam)), float(np.exp(log_beta))
    if not (np.isfinite(theta) and np.isfinite(beta) and theta > 0):
        return np.nan, np.nan
    return theta, beta


def fit_fragility_curve(x_ln, y):
    """A1's fitted curve even when it diverged: the curve at the wall is flat
    at the base rate and is still scored (unweighted; per-earthquake Brier)."""
    lam, log_beta, _ = _fragility_mle(x_ln, y, np.ones_like(y))
    with np.errstate(over="ignore"):
        theta = float(np.exp(lam))
        beta = float(np.exp(min(log_beta, LOG_BETA_MAX)))
    return theta, beta


def fit_probit(x, y, w=None):
    """A2 by Fisher scoring with step halving, from the intercept-only fit.

    Returns {b0, b1, crossing} (crossing nan when b1 <= 0), or None.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    X = np.column_stack([np.ones_like(x), x])

    def loglik(b):
        P = np.clip(norm.cdf(np.clip(X @ b, -8.0, 8.0)), 1e-12, 1 - 1e-12)
        return float(np.sum(w * (y * np.log(P) + (1 - y) * np.log(1 - P))))

    pbar = np.clip(np.sum(w * y) / np.sum(w), 1e-12, 1 - 1e-12)
    b = np.array([norm.ppf(pbar), 0.0])
    ll = loglik(b)
    for _ in range(200):
        eta = np.clip(X @ b, -8.0, 8.0)
        P = np.clip(norm.cdf(eta), 1e-12, 1 - 1e-12)
        d = norm.pdf(eta)
        Wt = w * np.maximum(d * d / (P * (1 - P)), 1e-10)
        u = w * d * (y - P) / (P * (1 - P))
        try:
            step = np.linalg.solve(X.T @ (X * Wt[:, None]) + 1e-10 * np.eye(2),
                                   X.T @ u)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(step)):
            return None
        t, improved = 1.0, False
        for _h in range(40):
            cand = b + t * step
            if loglik(cand) >= ll - 1e-12:
                b, ll, improved = cand, loglik(cand), True
                break
            t *= 0.5
        if not improved or np.max(np.abs(t * step)) < 1e-11:
            break
    b0, b1 = float(b[0]), float(b[1])
    if not (np.isfinite(b0) and np.isfinite(b1)):
        return None
    return {"b0": b0, "b1": b1, "crossing": -b0 / b1 if b1 > 0 else np.nan}


def p_a1(I, theta, beta):
    return norm.cdf((np.log(I) - np.log(theta)) / beta)


def p_a2(I, b0, b1):
    return norm.cdf(b0 + b1 * I)


def brier(p, y, w=None):
    w = np.ones_like(y) if w is None else w
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def thresholds(I, y, w=None):
    """{'A1': theta, 'A2': crossing}, nan where an estimator has none."""
    w = np.ones(len(I)) if w is None else w
    nz = I > 0
    a1 = np.nan
    if nz.sum() >= MIN_N_FRAGILITY and len(np.unique(y[nz])) == 2:
        a1, _ = fit_fragility(np.log(I[nz]), y[nz], w[nz])
    pb = fit_probit(I, y, w)
    return {"A1": a1, "A2": np.nan if pb is None else pb["crossing"]}


def _interval(draws):
    """95 % interval from the usable (finite, positive) bootstrap thresholds."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d) & (d > 0)]
    return percentile_ci(d) if len(d) >= MIN_DRAWS else (np.nan, np.nan)


def thresholds_pooled_ci(I, y, ev, rng):
    """Event-weighted pooled thresholds with cluster-bootstrap intervals.

    Each resample rebuilds the event weights on the earthquakes it drew.
    Returns {estimator: (threshold, lo, hi)}.
    """
    obs = thresholds(I, y, event_weights(ev))
    keys, pos = clusters(ev)
    draws = {k: [] for k in obs}
    for _ in range(N_BOOT):
        idx = cluster_draw(keys, pos, rng)
        if len(np.unique(y[idx])) < 2:
            continue
        for k, v in thresholds(I[idx], y[idx], event_weights(ev[idx])).items():
            draws[k].append(v)
    return {k: (obs[k], *_interval(draws[k])) for k in obs}


def thresholds_within_ci(I, y, rng):
    """Thresholds within one earthquake, with sounding-bootstrap intervals."""
    obs = thresholds(I, y)
    draws = {k: [] for k in obs}
    for _ in range(N_BOOT):
        j = rng.integers(0, len(I), len(I))
        if len(np.unique(y[j])) < 2:
            continue
        for k, v in thresholds(I[j], y[j]).items():
            draws[k].append(v)
    return {k: (obs[k], *_interval(draws[k])) for k in obs}


def curve_bands(I, y, ev, xg, rng, n_boot=1000):
    """Pointwise 95 % cluster-bootstrap bands of the A1 and A2 curves on the
    grid `xg`. Draws where a fit fails are dropped."""
    order = np.argsort(ev, kind="stable")
    ev_s, I_s, y_s = ev[order], I[order], y[order]
    keys, starts = np.unique(ev_s, return_index=True)
    bounds = list(starts) + [len(ev_s)]
    blocks = [(I_s[a:b], y_s[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    a1, a2 = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        Ib = np.concatenate([blocks[k][0] for k in pick])
        yb = np.concatenate([blocks[k][1] for k in pick])
        if yb.min() == yb.max():
            continue
        wb = event_weights(np.concatenate(
            [np.full(len(blocks[k][0]), keys[k]) for k in pick]))
        nz = Ib > 0
        if nz.sum() > 10 and yb[nz].min() < yb[nz].max():
            th, be = fit_fragility(np.log(Ib[nz]), yb[nz], wb[nz])
            if np.isfinite(th) and np.isfinite(be):
                a1.append(p_a1(xg, th, be))
        pb = fit_probit(Ib, yb, wb)
        if pb is not None:
            a2.append(norm.cdf(np.clip(pb["b0"] + pb["b1"] * xg, -8, 8)))
    return {m: (np.percentile(np.vstack(a), 2.5, axis=0),
                np.percentile(np.vstack(a), 97.5, axis=0))
            for m, a in (("A1", a1), ("A2", a2))}


def roc_band(y, s, groups, grid, rng):
    """Pointwise 95 % cluster-bootstrap band of the ROC curve (true positive
    rate on a fixed grid of false positive rates)."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    keys, pos = clusters(groups)
    curves = []
    for _ in range(N_BOOT):
        idx = cluster_draw(keys, pos, rng)
        if len(np.unique(y[idx])) < 2:
            continue
        f, t, _ = roc_curve(y[idx], s[idx])
        curves.append(np.interp(grid, f, t))
    C = np.asarray(curves)
    return np.percentile(C, 2.5, axis=0), np.percentile(C, 97.5, axis=0)
