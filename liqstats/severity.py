"""Severity-grade prediction from LPI and LSN: models, decision rules, scoring.

Four models predict the grade 0-3:

  cutpoints    three cutpoints c1 <= c2 <= c3 on one index (LPI or LSN);
               grade = number of cutpoints at or below the index. Chosen to
               maximise quadratic-weighted kappa by a coordinate scan over the
               (weighted) 1st-99th percentiles of the index.
  ordinal      proportional-odds (cumulative) logistic regression on LPI + LSN
  multinomial  multinomial logistic regression on LPI + LSN

The two logistic models turn their predicted probabilities into a grade with
the kappa-tuned rule: the expected grade E[g] = sum_g g P(g) is cut into four
grades by cutpoints fitted, like the univariate ones, on the training data.

TRAINING WEIGHTS. Across earthquakes, every earthquake's total weight is
capped at K soundings: w = min(1, K / n_e) (`cap_weights`). The weights shape
the fits only; every kappa reported is computed on unweighted soundings.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from statsmodels.discrete.discrete_model import MNLogit
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools.numdiff import approx_fprime, approx_hess

from .stats import N_BOOT

LEVELS = [0, 1, 2, 3]
GRADES = np.arange(4, dtype=float)
BOOT_SEED = 20260902      # pooled-kappa event bootstrap (one generator per call)
K_ARM = 25.0              # the cap used in the paper


def _ones(w, n):
    return np.ones(n, dtype=float) if w is None else np.asarray(w, dtype=float)


def cap_weights(ev, K):
    """w_i = min(1, K / n_e), with n_e the size of the sounding's earthquake in
    the pool `ev`; K = inf gives unit weights."""
    ev = np.asarray(ev)
    if not np.isfinite(K):
        return np.ones(len(ev), dtype=float)
    sizes = pd.Series(ev).value_counts()
    return np.minimum(1.0, K / pd.Series(ev).map(sizes).to_numpy(dtype=float))


def kish_ess(w):
    """Effective number of soundings, (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w * w).sum())


def quadratic_kappa(y, pred, w=None):
    """Cohen's kappa with quadratic weights; nan if the true grades are all
    equal (kappa then measures nothing)."""
    y = np.asarray(y, dtype=int)
    w = _ones(w, len(y))
    if len(np.unique(y[w > 0])) < 2:
        return np.nan
    O = np.zeros((4, 4))
    for a, p, wi in zip(y, pred, w):
        O[int(a), int(p)] += wi
    W = np.array([[(i - j) ** 2 for j in range(4)] for i in range(4)],
                 dtype=float) / 9.0
    E = np.outer(O.sum(axis=1) / O.sum(), O.sum(axis=0) / O.sum())
    den = float((W * E).sum())
    return 1.0 - float((W * O / O.sum()).sum()) / den if den > 0 else np.nan


def kappa_event_ci(y, pred, events, seed=BOOT_SEED):
    """95 % interval of a pooled kappa from a bootstrap over earthquakes."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(events)
    idx = {e: np.flatnonzero(events == e) for e in uniq}
    out = []
    for _ in range(N_BOOT):
        rows = np.concatenate([idx[e] for e in rng.choice(uniq, len(uniq), True)])
        k = quadratic_kappa(y[rows], pred[rows])
        if np.isfinite(k):
            out.append(k)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ── cutpoints ───────────────────────────────────────────────────────────────

def wquantile(x, q, w=None):
    """Weighted quantile; equals np.quantile on the rows replicated w times."""
    x = np.asarray(x, dtype=float).ravel()
    w = _ones(w, len(x))
    keep = w > 0
    x, w = x[keep], w[keep]
    o = np.argsort(x, kind="mergesort")
    x, w = x[o], w[o]
    N = w.sum()
    cum = np.cumsum(w)
    qq = np.atleast_1d(np.asarray(q, dtype=float))
    pos = qq * (N - 1.0)

    def at(k):
        return x[np.searchsorted(cum, np.clip(k, 0, N - 1), side="right")
                 .clip(0, len(x) - 1)]

    lo, hi = np.floor(pos), np.ceil(pos)
    vlo, vhi = at(lo), at(hi)
    out = vlo + (pos - lo) * (vhi - vlo)
    return out if out.size > 1 else float(out[0])


def apply_cuts(x, cuts):
    """Grade = number of cutpoints at or below x."""
    return np.digitize(np.asarray(x, dtype=float), np.sort(cuts)).astype(int)


def fit_cutpoints(x, y, w=None):
    """Three kappa-maximising cutpoints on x. Returns (cuts, weighted kappa)."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=int)
    w = _ones(w, len(y))
    x, y, w = x[w > 0], y[w > 0], w[w > 0]
    grid = np.unique(np.atleast_1d(wquantile(x, np.linspace(0.01, 0.99, 99), w)))
    # start at the empirical grade quantiles, then coordinate-ascend on kappa
    share = [float((w * (y <= c)).sum() / w.sum()) for c in (0, 1, 2)]
    cuts = np.sort(np.array([float(wquantile(x, s, w)) for s in share]))
    best = quadratic_kappa(y, apply_cuts(x, cuts), w=w)
    best = -np.inf if not np.isfinite(best) else best
    for _ in range(6):
        improved = False
        for j in range(3):
            lo = cuts[j - 1] if j > 0 else -np.inf
            hi = cuts[j + 1] if j < 2 else np.inf
            for t in grid[(grid >= lo) & (grid <= hi)]:
                trial = cuts.copy()
                trial[j] = t
                k = quadratic_kappa(y, apply_cuts(x, trial), w=w)
                if np.isfinite(k) and k > best + 1e-12:
                    best, cuts, improved = k, trial, True
        if not improved:
            break
    return cuts, float(best)


# ── logistic models ─────────────────────────────────────────────────────────

def _standardise(Xtr, Xte, w):
    """Centre and scale on the (weighted) training moments."""
    W = w.sum()
    mu = (w[:, None] * Xtr).sum(axis=0) / W
    sd = np.sqrt((w[:, None] * (Xtr - mu) ** 2).sum(axis=0) / W)
    sd = np.where(sd > 1e-12 * np.maximum(1.0, np.abs(mu)), sd, 1.0)
    return (Xtr - mu) / sd, (Xte - mu) / sd, mu, sd


class _WeightedOrderedModel(OrderedModel):
    def __init__(self, endog, exog, w_obs, **kw):
        super().__init__(endog, exog, **kw)
        self.w_obs = np.asarray(w_obs, dtype=float)

    def loglikeobs(self, params):
        return self.w_obs * super().loglikeobs(params)

    def loglike(self, params):
        return float(np.sum(self.loglikeobs(params)))

    def score(self, params):
        return approx_fprime(np.asarray(params, float), self.loglike,
                             centered=True)

    def hessian(self, params):
        return approx_hess(np.asarray(params, float), self.loglike)


class _WeightedMNLogit(MNLogit):
    def __init__(self, endog, exog, w_obs, **kw):
        super().__init__(endog, exog, **kw)
        self.w_obs = np.asarray(w_obs, dtype=float)

    def loglikeobs(self, params):
        ll = np.asarray(super().loglikeobs(params))
        return (self.w_obs[:, None] * ll) if ll.ndim == 2 else (self.w_obs * ll)

    def loglike(self, params):
        return float(np.sum(self.loglikeobs(params)))

    def score(self, params):
        p = np.asarray(params, float).reshape(self.K, -1, order="F")
        first = self.wendog[:, 1:] - self.cdf(np.dot(self.exog, p))[:, 1:]
        return np.dot((self.w_obs[:, None] * first).T, self.exog).flatten()

    def hessian(self, params):
        return approx_hess(np.asarray(params, float).ravel(), self.loglike)


def _widen(p, classes):
    """(n, k_present) probabilities -> (n, 4); absent grades get 0."""
    out = np.zeros((p.shape[0], 4))
    for j, c in enumerate(classes):
        out[:, int(c)] = p[:, j]
    return out


def fit_logit(family, Xtr, ytr, Xte, w=None):
    """Fit 'ordinal' or 'multinomial' on standardised features.

    Returns dict(proba_train, proba_test, and for the ordinal model the raw-unit
    coefficients `beta` and thresholds `theta`).
    """
    w = _ones(w, len(ytr))
    keep = w > 0
    Xtr, ytr, w = Xtr[keep], np.asarray(ytr)[keep], w[keep]
    classes = np.unique(ytr)
    Xs, Xts, mu, sd = _standardise(Xtr, Xte, w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if family == "ordinal":
            m = _WeightedOrderedModel(ytr, Xs, w_obs=w, distr="logit")
            r = m.fit(method="bfgs", maxiter=2000, disp=False)
            out = {"proba_test": _widen(np.asarray(m.predict(r.params, exog=Xts)), classes),
                   "proba_train": _widen(np.asarray(m.predict(r.params, exog=Xs)), classes)}
            k = Xs.shape[1]
            coef = np.asarray(r.params[:k], dtype=float)
            thr = np.asarray(m.transform_threshold_params(
                np.asarray(r.params[k:], dtype=float)), dtype=float)
            thr = thr[np.isfinite(thr)]
            # raw units: logit P(G <= k) = theta_k - beta'x
            out["beta"] = coef / sd
            out["theta"] = thr + float(np.sum(coef * mu / sd))
            return out
        Xc = np.column_stack([np.ones(len(Xs)), Xs])
        Xtc = np.column_stack([np.ones(len(Xts)), Xts])
        r = _WeightedMNLogit(ytr, Xc, w_obs=w).fit(method="bfgs", maxiter=2000,
                                                   disp=False)
        return {"proba_test": _widen(np.asarray(r.predict(Xtc)), classes),
                "proba_train": _widen(np.asarray(r.predict(Xc)), classes)}


def ordinal_proba(X, beta, theta):
    """Grade probabilities of the ordinal model in raw index units."""
    eta = np.asarray(X, float) @ np.asarray(beta, float)
    cum = 1.0 / (1.0 + np.exp(-(np.asarray(theta, float)[None, :] - eta[:, None])))
    cum = np.column_stack([np.zeros(len(eta)), cum, np.ones(len(eta))])
    return np.diff(cum, axis=1)


# ── one fit, one prediction ────────────────────────────────────────────────

MODELS = [("LPI cutpoints", "cutpoints", ["LPI"]),
          ("LSN cutpoints", "cutpoints", ["LSN"]),
          ("LPI+LSN ordinal", "ordinal", ["LPI", "LSN"]),
          ("LPI+LSN multinomial", "multinomial", ["LPI", "LSN"])]


def features(df, model, pl):
    _, _, idx = next(m for m in MODELS if m[0] == model)
    return df[[f"{i}_{pl}" for i in idx]].to_numpy(dtype=float)


def fit_predict(model, Xtr, ytr, Xte, w=None):
    """Train one model (with its decision rule) and predict grades for Xte."""
    family = next(m[1] for m in MODELS if m[0] == model)
    if family == "cutpoints":
        cuts, _ = fit_cutpoints(Xtr[:, 0], ytr, w)
        return apply_cuts(Xte[:, 0], cuts)
    f = fit_logit(family, Xtr, ytr, Xte, w)
    w_kt = None if w is None else np.asarray(w)[np.asarray(w) > 0]
    y_kt = ytr if w is None else np.asarray(ytr)[np.asarray(w) > 0]
    cuts, _ = fit_cutpoints(f["proba_train"] @ GRADES, y_kt, w_kt)
    return apply_cuts(f["proba_test"] @ GRADES, cuts)


def loeo(df, model, pl, K=K_ARM):
    """Leave-one-earthquake-out predictions: every sounding predicted by a
    model trained on the other earthquakes, capped at K."""
    EV = df["event"].to_numpy()
    y = df["grade"].to_numpy()
    X = features(df, model, pl)
    pred = np.full(len(y), -1, dtype=int)
    for ev in np.array(sorted(pd.unique(EV))):
        te, tr = np.flatnonzero(EV == ev), np.flatnonzero(EV != ev)
        pred[te] = fit_predict(model, X[tr], y[tr], X[te], cap_weights(EV[tr], K))
    assert (pred >= 0).all()
    return pred


def ordinal_rule(X, y, w):
    """The full-data ordinal model and its kappa-tuned rule, expressed as
    three cutpoints on eta = beta'x (E[g] is monotone in eta, so a cutpoint on
    E[g] is a cutpoint on eta). Returns dict(beta, theta, eta_cuts)."""
    f = fit_logit("ordinal", X, y, X, w)
    beta, theta = f["beta"], f["theta"]
    eta = X @ beta
    # (elementwise product then sum, not a matrix product: the cutpoints sit
    # exactly on observed E[g] values, so the last bit matters)
    Eg = (ordinal_proba(X, beta, theta) * np.arange(4)).sum(axis=1)
    eg_cuts, _ = fit_cutpoints(Eg, y, w)
    pred = apply_cuts(Eg, eg_cuts)

    def eg_of_eta(e):
        return 3 - sum(1.0 / (1.0 + np.exp(-(t - e))) for t in theta)

    lo, hi = float(eta.min()) - 20.0, float(eta.max()) + 20.0
    eta_cuts = np.array([brentq(lambda e, c=c: eg_of_eta(e) - c, lo, hi)
                         for c in eg_cuts])
    assert (apply_cuts(eta, eta_cuts) == pred).all(), "eta rule != E[g] rule"
    return {"beta": beta, "theta": theta, "eta_cuts": eta_cuts}


# ── within one earthquake ──────────────────────────────────────────────────

N_SPLITS = 25
TEST_FRAC = 0.30
SPLIT_SEED = {"Darfield": 20260820, "Chi Chi": 20260901}


def stratified_split(y, rng):
    """70/30 train/test split, stratified by grade."""
    te = []
    for g in np.unique(y):
        idx = np.flatnonzero(y == g)
        rng.shuffle(idx)
        te.append(idx[:max(1, int(round(TEST_FRAC * len(idx))))])
    te = np.concatenate(te)
    return np.setdiff1d(np.arange(len(y)), te), te
