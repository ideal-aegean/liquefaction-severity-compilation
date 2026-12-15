"""Severity prediction from LPI and LSN: Tables 10-13, Figs. 11-12.

On the 1,696 graded soundings of 21 earthquakes. The four models and the
kappa-tuned decision rule are described in `liqstats/severity.py`.

  Table 10  leave-one-earthquake-out quadratic kappa (training earthquakes
            capped at K = 25): per scorable held-out earthquake, their average,
            and pooled over all 1,696 out-of-earthquake predictions with a 95 %
            bootstrap interval over earthquakes
  Fig. 11   Table 10 as a dot plot
  Table 11  within Darfield and Chi-Chi: median kappa over 25 stratified 70/30
            train/test splits (split seeds 20260820 and 20260901)
  Table 12  LPI cutpoints fitted on all graded soundings (K = 25), with their
            range over the 21 refits that each leave one earthquake out
  Table 13  the ordinal model fitted on all graded soundings (K = 25):
            coefficients (with their leave-one-earthquake-out range),
            thresholds, and the kappa-tuned cutpoints on eta = b_LPI LPI +
            b_LSN LSN
  Fig. 12   the Table 13 model in the LPI-LSN plane

kappa_train is the kappa of the full-data model on the graded soundings, each
counted once (unweighted).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from liqstats.data import PL_LABEL, PLS, display, load, scorable_events
from liqstats.output import TextNumbers, write_table
from liqstats.severity import (K_ARM, MODELS, N_SPLITS, SPLIT_SEED, apply_cuts,
                               cap_weights, features, fit_cutpoints,
                               fit_logit, fit_predict, kappa_event_ci, loeo,
                               ordinal_rule, quadratic_kappa, stratified_split)
from liqstats.style import GRADE, MM, W, save

df = load(graded_only=True)
EV, Y = df.event.to_numpy(), df.grade.to_numpy()
EVENTS = np.array(sorted(pd.unique(EV)))
SCOR = scorable_events(df)
NAMES = [m[0] for m in MODELS]
SHORT = dict(zip(NAMES, ["LPI cut.", "LSN cut.", "Ord.", "Mult."]))
txt = TextNumbers("severity")
f2 = "{:.2f}".format

# ── leave-one-earthquake-out (Table 10, Fig. 11) ───────────────────────────
pred = {(m, pl): loeo(df, m, pl) for pl in PLS for m in NAMES}
pooled = {}
for key, p in pred.items():
    pooled[key] = (quadratic_kappa(Y, p), *kappa_event_ci(Y, p, EV))
per_ev = pd.DataFrame([
    dict(event=ev, model=m, PL=pl, N=int((EV == ev).sum()),
         kappa=quadratic_kappa(Y[EV == ev], pred[(m, pl)][EV == ev]))
    for ev in SCOR for pl in PLS for m in NAMES])

t10 = []
for ev in SCOR:
    g = per_ev[per_ev.event == ev]
    row = {"Earthquake": display(ev), "N": f"{g.N.iloc[0]:,}"}
    for pl in PLS:
        for m in NAMES:
            row[f"PL {PL_LABEL[pl]}: {SHORT[m]}"] = f2(
                g[(g.PL == pl) & (g.model == m)].kappa.iloc[0])
    t10.append(row)
row = {"Earthquake": "Average", "N": ""}
for pl in PLS:
    for m in NAMES:
        row[f"PL {PL_LABEL[pl]}: {SHORT[m]}"] = f2(
            per_ev[(per_ev.PL == pl) & (per_ev.model == m)].kappa.mean())
t10.append(row)
row = {"Earthquake": "Pooled, 21 earthquakes", "N": f"{len(df):,}"}
for pl in PLS:
    for m in NAMES:
        k, lo, hi = pooled[(m, pl)]
        row[f"PL {PL_LABEL[pl]}: {SHORT[m]}"] = f"{k:.2f} [{lo:.2f}, {hi:.2f}]"
t10.append(row)
write_table(pd.DataFrame(t10), "Table10_loeo_kappa")
write_table(pd.concat([per_ev.assign(event=per_ev.event.map(display)),
                       pd.DataFrame([dict(event="Pooled", model=m, PL=pl,
                                          N=len(df), kappa=v[0], lo=v[1],
                                          hi=v[2])
                                     for (m, pl), v in pooled.items()])]),
            "Fig11_kappa")

# ── Fig. 11 ─────────────────────────────────────────────────────────────────
STYLE = {"LPI cutpoints": ("#4477AA", "o"), "LSN cutpoints": ("#EE6677", "s"),
         "LPI+LSN ordinal": ("#228833", "^"),
         "LPI+LSN multinomial": ("#AA3377", "D")}
OFFSET = dict(zip(NAMES, (-0.24, -0.08, 0.08, 0.24)))
order = ["Pooled"] + SCOR
fig, axes = plt.subplots(1, 2, figsize=(W, 105 * MM), sharey=True)
for ax, pl, letter in zip(axes, PLS, "ab"):
    ax.axvline(0, color="0.3", lw=0.6)
    ax.axhline(0.5, color="0.6", lw=0.5)
    for m, (col, mk) in STYLE.items():
        k = [pooled[(m, pl)][0]] + [
            per_ev[(per_ev.event == e) & (per_ev.PL == pl)
                   & (per_ev.model == m)].kappa.iloc[0] for e in SCOR]
        yy = np.arange(len(order)) + OFFSET[m]
        ax.scatter(k, yy, s=10, marker=mk, color=col, lw=0, zorder=3, label=m)
        _, lo, hi = pooled[(m, pl)]
        ax.plot([lo, hi], [yy[0], yy[0]], color=col, lw=0.6, zorder=2)
    ax.set_xlim(-0.75, 1.0)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.grid(axis="x", color="0.9", lw=0.4)
    ax.set_xlabel("Quadratic κ")
    ax.text(0.5, 1.01, f"PL = {PL_LABEL[pl]}", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7.5)
    ax.text(-0.02, 1.01, f"({letter})", transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="right", va="bottom")
n_of = per_ev.drop_duplicates("event").set_index("event").N
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([f"Pooled ({len(df):,})"]
                        + [f"{display(e)} ({n_of[e]:,})" for e in SCOR])
axes[0].set_ylim(len(order) - 0.5, -0.5)
axes[0].tick_params(axis="y", length=0)
h, l_ = axes[0].get_legend_handles_labels()
fig.legend(h, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.01),
           handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "Fig11")

# ── Table 11: within Darfield and Chi-Chi ──────────────────────────────────
t11 = []
for ev, seed in SPLIT_SEED.items():
    sub = df[EV == ev].reset_index(drop=True)
    y = sub.grade.to_numpy()
    rng = np.random.default_rng(seed)
    splits = [stratified_split(y, rng) for _ in range(N_SPLITS)]
    for pl in PLS:
        row = {"Earthquake": display(ev), "PL": PL_LABEL[pl]}
        for m in NAMES:
            X = features(sub, m, pl)
            k = [quadratic_kappa(y[te], fit_predict(m, X[tr], y[tr], X[te]))
                 for tr, te in splits]
            row[m] = f2(np.median(k))
        t11.append(row)
write_table(pd.DataFrame(t11), "Table11_within_event")

# ── Tables 12-13: full-data models and their leave-one-out refits ──────────
w25 = cap_weights(EV, K_ARM)
t12, t13, rules = [], [], {}
for pl in PLS:
    # Table 12: LPI cutpoints
    x = df[f"LPI_{pl}"].to_numpy(float)
    cuts, _ = fit_cutpoints(x, Y, w25)
    jack = np.array([fit_cutpoints(x[EV != e], Y[EV != e],
                                   cap_weights(EV[EV != e], K_ARM))[0]
                     for e in EVENTS])
    k, lo, hi = pooled[("LPI cutpoints", pl)]
    row = {"PL": PL_LABEL[pl]}
    for i in range(3):
        row[f"c{i + 1}"] = (f"{cuts[i]:.2f} ({jack[:, i].min():.2f} to "
                            f"{jack[:, i].max():.2f})")
    row["κtrain"] = f2(quadratic_kappa(Y, apply_cuts(x, cuts)))
    row["κLOEO"] = f"{k:.2f} [{lo:.2f}, {hi:.2f}]"
    t12.append(row)

    # Table 13: ordinal model
    X = features(df, "LPI+LSN ordinal", pl)
    r = ordinal_rule(X, Y, w25)
    rules[pl] = r
    jb = np.array([fit_logit("ordinal", X[EV != e], Y[EV != e], X[EV != e],
                             cap_weights(EV[EV != e], K_ARM))["beta"]
                   for e in EVENTS])
    k, lo, hi = pooled[("LPI+LSN ordinal", pl)]
    row = {"PL": PL_LABEL[pl]}
    for j, name in enumerate(("βLPI", "βLSN")):
        row[name] = (f"{r['beta'][j]:.4f} ({jb[:, j].min():.3f} to "
                     f"{jb[:, j].max():.3f})")
        same = int((np.sign(jb[:, j]) == np.sign(r["beta"][j])).sum())
        txt.add(f"{name}, PL = {PL_LABEL[pl]}: refits with the same sign",
                f"{same}/{len(jb)}")
    for i in range(3):
        row[f"θ{i + 1}"] = f"{r['theta'][i]:.3f}"
    for i in range(3):
        row[f"c{i + 1}"] = f"{r['eta_cuts'][i]:.4f}"
    row["κtrain"] = f2(quadratic_kappa(Y, apply_cuts(X @ r["beta"],
                                                     r["eta_cuts"])))
    row["κLOEO"] = f"{k:.2f} [{lo:.2f}, {hi:.2f}]"
    t13.append(row)
write_table(pd.DataFrame(t12), "Table12_lpi_cutpoints")
write_table(pd.DataFrame(t13), "Table13_ordinal")
txt.write()

# ── Fig. 12: the Table 13 model in the LPI-LSN plane ───────────────────────
# eta = c_k  <=>  LSN = (b_LPI LPI - c_k) / |b_LSN|   (b_LSN < 0)
MARK = ["o", "s", "^", "D"]
XMAX, YMAX = 58.0, 110.0
fig, axes = plt.subplots(1, 2, figsize=(W, 72 * MM), sharey=True)
for ax, pl, letter in zip(axes, PLS, "ab"):
    b_lpi, b_lsn = rules[pl]["beta"]
    cuts = rules[pl]["eta_cuts"]
    assert b_lsn < 0
    lpi, lsn = df[f"LPI_{pl}"].to_numpy(), df[f"LSN_{pl}"].to_numpy()
    gx, gy = np.linspace(0, XMAX, 600), np.linspace(0, YMAX, 600)
    GX, GY = np.meshgrid(gx, gy)
    ax.imshow(apply_cuts(b_lpi * GX + b_lsn * GY, cuts), origin="lower",
              extent=(0, XMAX, 0, YMAX), aspect="auto", alpha=0.22,
              cmap=ListedColormap(GRADE), vmin=-0.5, vmax=3.5,
              interpolation="nearest", zorder=0)
    # soundings in a fixed random order, so that no grade hides another
    for i in np.random.default_rng(0).permutation(len(Y)):
        ax.scatter(lpi[i], lsn[i], s=5, marker=MARK[Y[i]], c=GRADE[Y[i]],
                   edgecolors="0.25", linewidths=0.2, alpha=0.85, zorder=2)
    for c in cuts:
        ax.plot(gx, (b_lpi * gx - c) / -b_lsn, color="black", lw=0.8, zorder=10)
    yt = 0.95 * YMAX
    edges = np.r_[0, (cuts - b_lsn * yt) / b_lpi, XMAX]
    for k in range(4):
        lo, hi = max(edges[k], 0), min(edges[k + 1], XMAX)
        if hi - lo > 1.5:
            ax.text((lo + hi) / 2, yt, str(k), ha="center", va="center",
                    fontsize=7, fontweight="bold", zorder=11,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                              alpha=0.8))
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, YMAX)
    ax.set_xlabel("LPI")
    ax.text(0.5, 1.01, f"PL = {PL_LABEL[pl]}", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7.5)
    ax.text(-0.02, 1.01, f"({letter})", transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="right", va="bottom")
axes[0].set_ylabel("LSN")
h = [Line2D([], [], ls="none", marker=MARK[k], mfc=GRADE[k], mec="0.25",
            mew=0.3, ms=3.5, label=f"Observed grade {k}") for k in range(4)]
h.append(Line2D([], [], color="black", lw=0.8,
                label=r"Model boundary ($\eta = c_k$)"))
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01),
           handletextpad=0.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.11, 1, 1))
save(fig, "Fig12")
