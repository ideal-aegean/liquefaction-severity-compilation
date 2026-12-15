"""Fragility curves and thresholds: Tables 8-9, Figs. 8-10.

  Table 8  event-weighted pooled fits of A1 and A2 (thresholds with 95 %
           cluster-bootstrap intervals, dispersion, Brier scores)
  Table 9  Brier scores of the per-earthquake fits on the fittable earthquakes
  Fig. 8   the pooled thresholds and their intervals
  Fig. 9   the pooled curves with cluster-bootstrap bands and binned rates
  Fig. 10  thresholds within each fittable earthquake (sounding bootstrap)

Seeds: pooled-threshold intervals rng_for("threshold_ci", index, PL); the
curve bands of Fig. 9 draw from one generator seeded 47, and the per-earthquake
intervals from one generator seeded 45, in the order the loops below run.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import norm

from liqstats.binary import (MIN_N_FRAGILITY, brier, curve_bands, fit_fragility,
                             fit_fragility_curve, fit_probit, p_a1, p_a2,
                             thresholds_pooled_ci, thresholds_within_ci)
from liqstats.data import INDEX_PL, INDICES, PL_LABEL, PLS, display, \
    event_weights, fittable_events, load
from liqstats.output import TextNumbers, write_table
from liqstats.stats import rng_for
from liqstats.style import BLUE, IDX_C, MM, RED, W, panel, save

df = load()
EV, Y = df.event.to_numpy(), df.liq.to_numpy(float)
FIT = fittable_events(df)
W_EV = event_weights(EV)
txt = TextNumbers("thresholds")
p_w = float(np.average(Y, weights=W_EV))
txt.add("Event-weighted base rate", round(p_w, 3))
txt.add("Brier score of the event-weighted base rate", round(p_w * (1 - p_w), 3))
PANELS = [(i, p) for i in INDICES for p in PLS]       # figure panel order


def fmt_thr(v):
    """2 decimals below 10, 1 decimal from 10 up."""
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


# ── pooled, event-weighted fits ────────────────────────────────────────────
pooled, fits = [], {}
for col, idx, pl in INDEX_PL:
    I = df[col].to_numpy(float)
    nz = I > 0
    theta, beta = fit_fragility(np.log(I[nz]), Y[nz], W_EV[nz])
    pb = fit_probit(I, Y, W_EV)
    fits[(idx, pl)] = dict(theta=theta, beta=beta, b0=pb["b0"], b1=pb["b1"])
    ci = thresholds_pooled_ci(I, Y, EV, rng_for("threshold_ci", idx, pl))
    assert abs(ci["A1"][0] - theta) < 1e-12 and abs(ci["A2"][0] - pb["crossing"]) < 1e-12
    pooled.append(dict(
        Index=idx, PL=pl,
        A1=theta, A1_lo=ci["A1"][1], A1_hi=ci["A1"][2], A1_beta=beta,
        A2=pb["crossing"], A2_lo=ci["A2"][1], A2_hi=ci["A2"][2],
        # A2's dispersion on A1's scale: the lognormal with the same 50 %
        # crossing and the same slope there with respect to ln I has
        # beta = -1 / b0 (defined when b0 < 0 < b1)
        A2_beta_eq=-1 / pb["b0"] if pb["b0"] < 0 < pb["b1"] else np.nan,
        n_nonzero=int(nz.sum()), n_zero=int((~nz).sum()),
        brier_A1=brier(p_a1(I[nz], theta, beta), Y[nz], W_EV[nz]),
        brier_A2=brier(p_a2(I[nz], pb["b0"], pb["b1"]), Y[nz], W_EV[nz]),
        brier_A2_all=brier(p_a2(I, pb["b0"], pb["b1"]), Y, W_EV)))
pooled = pd.DataFrame(pooled)
write_table(pooled, "Fig8_pooled_fits")

t8 = []
for idx, pl in PANELS:
    r = pooled[(pooled.Index == idx) & (pooled.PL == pl)].iloc[0]
    t8.append({
        "Index": idx, "PL": PL_LABEL[pl],
        "A1 θ": f"{fmt_thr(r.A1)} [{fmt_thr(r.A1_lo)}, {fmt_thr(r.A1_hi)}]",
        "A1 β": f"{r.A1_beta:.2f}",
        "A2 crossing": f"{fmt_thr(r.A2)} [{fmt_thr(r.A2_lo)}, {fmt_thr(r.A2_hi)}]",
        "A2 β (equiv.)": f"{r.A2_beta_eq:.2f}",
        "Non-zero": r.n_nonzero,
        "Brier A1": f"{r.brier_A1:.3f}", "Brier A2": f"{r.brier_A2:.3f}",
        "Brier A2 (all rows)": f"{r.brier_A2_all:.3f}"})
    txt.add(f"Interval span hi/lo, A1, {idx} PL = {PL_LABEL[pl]}",
            round(r.A1_hi / r.A1_lo, 1))
    txt.add(f"Interval span hi/lo, A2, {idx} PL = {PL_LABEL[pl]}",
            round(r.A2_hi / r.A2_lo, 1))
    txt.add(f"Zero-index soundings (excluded from A1), {idx} PL = "
            f"{PL_LABEL[pl]}", r.n_zero)
write_table(pd.DataFrame(t8), "Table8_pooled_fits")

# ── Fig. 8: pooled thresholds ──────────────────────────────────────────────
XMAX = {"LPI": 15, "LSN": 30}
fig, axes = plt.subplots(2, 2, figsize=(W, 45 * MM), sharey=True)
for ax, (idx, pl), letter in zip(axes.flatten(), PANELS, "abcd"):
    r = pooled[(pooled.Index == idx) & (pooled.PL == pl)].iloc[0]
    for j, est in enumerate(("A1", "A2")):
        assert r[f"{est}_hi"] <= XMAX[idx]
        ax.plot([r[f"{est}_lo"], r[f"{est}_hi"]], [j, j], color=IDX_C[idx],
                lw=0.9)
        ax.plot(r[est], j, "D", ms=3.2, color=IDX_C[idx])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["A1  fragility median", "A2  probit crossing"])
    ax.set_ylim(1.5, -0.5)
    ax.set_xlim(0, XMAX[idx])
    ax.set_xlabel(f"{idx} threshold, PL = {PL_LABEL[pl]}")
    panel(ax, letter)
fig.tight_layout(h_pad=1.2, w_pad=1.2)
save(fig, "Fig8")

# ── Fig. 9: pooled curves, bands and binned rates ──────────────────────────


def wpercentile(x, w, qs):
    """Weighted percentiles (equal to np.percentile when weights are equal)."""
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o]
    cum = np.cumsum(w) - w
    return np.interp(np.asarray(qs, float), 100.0 * cum / cum[-1], x)


rng_bands = np.random.default_rng(47)
bands = {}
for col, idx, pl in INDEX_PL:                     # draws in this order
    I = df[col].to_numpy(float)
    nz = I > 0
    xg = np.logspace(np.log10(max(I[nz].min(), 1e-3)), np.log10(I[nz].max()),
                     200)
    bands[(idx, pl)] = (xg, curve_bands(I, Y, EV, xg, rng_bands))
write_table(pd.concat([pd.DataFrame({"Index": idx, "PL": pl, "model": m,
                                     "x": xg, "lo": b[m][0], "hi": b[m][1]})
                       for (idx, pl), (xg, b) in bands.items()
                       for m in ("A1", "A2")]), "Fig9_bands")

fig, axes = plt.subplots(2, 2, figsize=(W, 92 * MM), sharey=True)
for ax, (idx, pl), letter in zip(axes.flatten(), PANELS, "abcd"):
    I = df[f"{idx}_{pl}"].to_numpy(float)
    nz = I > 0
    f = fits[(idx, pl)]
    xg, b = bands[(idx, pl)]
    for m, c in (("A1", BLUE), ("A2", RED)):
        ax.fill_between(xg, b[m][0], b[m][1], color=c, alpha=0.15, lw=0)
    ax.plot(xg, p_a1(xg, f["theta"], f["beta"]), "--", color=BLUE, lw=1.1,
            label="A1  probit on ln I")
    ax.plot(xg, norm.cdf(np.clip(f["b0"] + f["b1"] * xg, -8, 8)), "-",
            color=RED, lw=1.1, label="A2  probit on I")
    edges = np.unique(wpercentile(I[nz], W_EV[nz], np.linspace(0, 100, 9)))
    bb = pd.DataFrame({"I": I[nz], "y": Y[nz], "w": W_EV[nz]})
    bb["bin"] = pd.cut(bb["I"], bins=edges, include_lowest=True)
    emp = bb.groupby("bin", observed=True).apply(
        lambda g: pd.Series({
            "rate": np.average(g["y"], weights=g["w"]),
            "mid": wpercentile(g["I"].to_numpy(), g["w"].to_numpy(), [50])[0]}),
        include_groups=False)
    ax.plot(emp["mid"], emp["rate"], "o", ms=3.5, mfc="black", mec="black",
            label="Binned rate (octiles)")
    if (~nz).any():
        ax.plot(xg[0], np.average(Y[~nz], weights=W_EV[~nz]), "s", ms=3.8,
                mfc="white", mec="black", mew=0.8,
                label="I = 0 (excluded from A1)")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="#999999", lw=0.4, ls=":")
    ax.set_xlabel(f"{idx}, PL = {PL_LABEL[pl]}")
    if letter in "ac":
        ax.set_ylabel("P(manifestation)")
    if letter == "a":
        ax.legend(loc="upper left", fontsize=5.5, handlelength=1.8)
    panel(ax, letter)
fig.tight_layout(h_pad=1.0, w_pad=1.0)
save(fig, "Fig9")

# ── per-earthquake fits: Fig. 10 and Table 9 ───────────────────────────────
rng_within = np.random.default_rng(45)
per_ev, brier_rows = [], []
for col, idx, pl in INDEX_PL:                     # draws in this order
    for ev in FIT:
        m = EV == ev
        I, y = df.loc[m, col].to_numpy(float), Y[m]
        ci = thresholds_within_ci(I, y, rng_within)
        for est, (v, lo, hi) in ci.items():
            ok = np.isfinite(v) and v > 0
            per_ev.append(dict(Index=idx, PL=pl, Earthquake=display(ev),
                               estimator=est,
                               threshold=(0.0 if np.isfinite(v) and v <= 0
                                          else v),
                               lo=lo if ok else np.nan,
                               hi=hi if ok else np.nan))
        # Brier scores (unweighted: one earthquake) on the non-zero soundings,
        # which both curves can use
        nz = I > 0
        p_nz = y[nz].mean()
        rec = dict(Index=idx, PL=pl, Earthquake=display(ev),
                   n_nonzero=int(nz.sum()), brier_base=p_nz * (1 - p_nz),
                   brier_A1=np.nan, brier_A2=np.nan)
        if nz.sum() >= MIN_N_FRAGILITY and len(np.unique(y[nz])) == 2:
            th, be = fit_fragility_curve(np.log(I[nz]), y[nz])
            rec["brier_A1"] = brier(p_a1(I[nz], th, be), y[nz])
        pb = fit_probit(I, y)
        if pb is not None and len(np.unique(y[nz])) == 2:
            rec["brier_A2"] = brier(p_a2(I[nz], pb["b0"], pb["b1"]), y[nz])
        brier_rows.append(rec)
per_ev = pd.DataFrame(per_ev)
write_table(per_ev, "Fig10_thresholds_per_event")
brier_pe = pd.DataFrame(brier_rows)

t9 = []
for idx in INDICES:
    for ev in FIT:
        row = {"Index": idx, "Earthquake": display(ev)}
        for pl in PLS:
            b = brier_pe[(brier_pe.Index == idx) & (brier_pe.PL == pl)
                         & (brier_pe.Earthquake == display(ev))].iloc[0]
            t = PL_LABEL[pl]
            row[f"Non-zero ({t})"] = b.n_nonzero
            row[f"Brier base rate ({t})"] = f"{b.brier_base:.3f}"
            row[f"Brier A1 ({t})"] = f"{b.brier_A1:.3f}"
            row[f"Brier A2 ({t})"] = f"{b.brier_A2:.3f}"
        t9.append(row)
write_table(pd.DataFrame(t9), "Table9_brier_per_event")

# ── Fig. 10 ─────────────────────────────────────────────────────────────────
EST = [("A1", "o", BLUE), ("A2", "s", RED)]
XL = (0.01, 100)
order = [display(e) for e in FIT]
fig, axes = plt.subplots(2, 2, figsize=(W, 105 * MM), sharey=True)
for ax, (idx, pl), letter in zip(axes.flatten(), PANELS, "abcd"):
    for k, (est, mk, c) in enumerate(EST):
        for i, ev in enumerate(order):
            r = per_ev[(per_ev.Index == idx) & (per_ev.PL == pl)
                       & (per_ev.Earthquake == ev)
                       & (per_ev.estimator == est)].iloc[0]
            yy = i + (k - 0.5) * 0.24
            if pd.isna(r.threshold):
                ax.plot(XL[0] * 1.4, yy, "x", ms=3, color=c, mew=0.7)
                continue
            if r.threshold <= 0:
                ax.text(XL[0] * 1.2, yy, "0", fontsize=5.5, va="center",
                        color=c)
                continue
            lo = max(r.lo, XL[0]) if pd.notna(r.lo) else r.threshold
            hi = min(r.hi, XL[1]) if pd.notna(r.hi) else r.threshold
            ax.plot([lo, hi], [yy, yy], color=c, lw=0.7)
            if pd.notna(r.hi) and r.hi > XL[1]:
                ax.plot(XL[1], yy, ">", ms=2.5, color=c)
            if pd.notna(r.lo) and r.lo < XL[0]:
                ax.plot(XL[0], yy, "<", ms=2.5, color=c)
            if r.threshold <= XL[1]:
                ax.plot(r.threshold, yy, mk, ms=3, mfc=c, mec=c)
            else:
                ax.plot(XL[1], yy, mk, ms=3, mfc="white", mec=c)
    ax.set_xscale("log")
    ax.set_xlim(*XL)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel(f"{idx} threshold, PL = {PL_LABEL[pl]}")
    panel(ax, letter)
fig.legend(handles=[Line2D([], [], marker=m, ls="-", lw=0.7, ms=3, color=c,
                           label=e) for e, m, c in EST]
           + [Line2D([], [], marker="x", ls="none", ms=3, color="#444444",
                     label="no threshold")],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=6)
fig.tight_layout(h_pad=1.0, w_pad=1.0, rect=(0, 0, 1, 0.97))
save(fig, "Fig10")

# ── per-earthquake numbers quoted in the discussion ────────────────────────
GOOD = ["Darfield", "Loma Prieta", "Tohoku-oki", "Kobe"]
for idx, pl in PANELS:
    g = per_ev[(per_ev.Index == idx) & (per_ev.PL == pl)
               & per_ev.Earthquake.isin(GOOD)]
    a2 = g[g.estimator == "A2"].set_index("Earthquake").loc[GOOD]
    txt.add(f"A2 crossings ({', '.join(GOOD)}), {idx} PL = {PL_LABEL[pl]}",
            ", ".join(f"{v:.1f}" for v in a2.threshold))
    txt.add(f"A2 intervals ({', '.join(GOOD)}), {idx} PL = {PL_LABEL[pl]}",
            "; ".join(f"[{lo:.1f}, {hi:.1f}]" for lo, hi in zip(a2.lo, a2.hi)))
    # how far the four earthquakes agree: max/min of one estimator's
    # thresholds across them
    for est in ("A1", "A2"):
        v = g[g.estimator == est].threshold
        assert (v > 0).all()
        txt.add(f"Max/min of the {est} thresholds across {', '.join(GOOD)}, "
                f"{idx} PL = {PL_LABEL[pl]}", round(v.max() / v.min(), 2))
txt.write()
