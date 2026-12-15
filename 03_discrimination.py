"""Rank discrimination of manifestation: Table 7, Figs. 6-7.

AUC of LPI and LSN against the binary outcome on all 1,708 soundings, pooled
(95 % cluster-bootstrap interval over the 22 earthquakes) and within each
fittable earthquake (95 % sounding-bootstrap interval); pooled ROC curves with
cluster-bootstrap bands.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from liqstats.binary import roc_band
from liqstats.data import INDEX_PL, INDICES, PL_LABEL, PLS, display, load, \
    fittable_events
from liqstats.output import write_table
from liqstats.stats import auc_cluster_ci, auc_row_ci, rng_for
from liqstats.style import IDX_C, MM, W, panel, save

df = load()
EV, Y = df.event.to_numpy(), df.liq.to_numpy(float)
FIT = fittable_events(df)

rows = []
for col, idx, pl in INDEX_PL:
    a, lo, hi = auc_cluster_ci(Y, df[col], EV, rng_for("auc", idx, pl, "Pooled"))
    rows.append(dict(Earthquake="Pooled", Index=idx, PL=pl, N=len(df),
                     liq_pct=100 * Y.mean(), AUC=a, lo=lo, hi=hi))
    for ev in FIT:
        m = EV == ev
        a, lo, hi = auc_row_ci(Y[m], df.loc[m, col],
                               rng_for("event_auc", idx, pl, ev))
        rows.append(dict(Earthquake=ev, Index=idx, PL=pl, N=int(m.sum()),
                         liq_pct=100 * Y[m].mean(), AUC=a, lo=lo, hi=hi))
auc = pd.DataFrame(rows)
write_table(auc.assign(Earthquake=auc.Earthquake.map(display)), "Fig7_auc")

# ── Table 7 ─────────────────────────────────────────────────────────────────
t7 = []
for ev in FIT + ["Pooled"]:
    g = auc[auc.Earthquake == ev]
    row = {"Earthquake": "Pooled, 22 events" if ev == "Pooled" else display(ev),
           "n": int(g.N.iloc[0]), "Liq. (%)": f"{g.liq_pct.iloc[0]:.1f}"}
    for idx in INDICES:
        for pl in PLS:
            r = g[(g.Index == idx) & (g.PL == pl)].iloc[0]
            row[f"{idx} ({PL_LABEL[pl]})"] = (f"{r.AUC:.3f} "
                                              f"[{r.lo:.2f}, {r.hi:.2f}]")
    t7.append(row)
write_table(pd.DataFrame(t7), "Table7_auc")

# ── Fig. 6: pooled ROC curves with cluster-bootstrap bands ─────────────────
grid = np.linspace(0, 1, 101)
fig, axes = plt.subplots(1, 2, figsize=(W, 62 * MM))
for ax, pl, letter in zip(axes, PLS, "ab"):
    for idx, ls in (("LPI", "-"), ("LSN", "--")):
        s = df[f"{idx}_{pl}"].to_numpy(float)
        f, t, _ = roc_curve(Y, s)
        lo, hi = roc_band(Y, s, EV, grid, rng_for("roc_band", idx, pl))
        a = auc[(auc.Earthquake == "Pooled") & (auc.Index == idx)
                & (auc.PL == pl)].AUC.iloc[0]
        ax.fill_between(grid, lo, hi, color=IDX_C[idx], alpha=0.18, lw=0)
        ax.plot(f, t, color=IDX_C[idx], ls=ls, lw=1.1,
                label=f"{idx}  AUC = {a:.3f}")
    ax.plot([0, 1], [0, 1], ls=":", color="#777777", lw=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.text(0.97, 0.30, f"PL = {PL_LABEL[pl]}", transform=ax.transAxes,
            ha="right", fontsize=7)
    ax.legend(loc="lower right")
    panel(ax, letter)
fig.tight_layout(w_pad=2)
save(fig, "Fig6")

# ── Fig. 7: AUC per fittable earthquake and pooled ─────────────────────────
rows_ = FIT + ["Pooled"]
fig, axes = plt.subplots(1, 2, figsize=(W, 62 * MM), sharey=True)
for ax, idx, letter in zip(axes, INDICES, "ab"):
    for pl, mk, mfc, dy in (("0.5", "o", IDX_C[idx], -0.15),
                            ("0.16", "s", "white", 0.15)):
        for i, ev in enumerate(rows_):
            r = auc[(auc.Earthquake == ev) & (auc.Index == idx)
                    & (auc.PL == pl)].iloc[0]
            ax.plot([r.lo, r.hi], [i + dy] * 2, color=IDX_C[idx], lw=0.8)
            ax.plot(r.AUC, i + dy, mk, ms=3.2, mfc=mfc, mec=IDX_C[idx],
                    mew=0.8, label=f"PL = {PL_LABEL[pl]}" if i == 0 else None)
    ax.axvline(0.5, color="#777777", ls=":", lw=0.6)
    ax.axhline(len(FIT) - 0.5, color="#BBBBBB", lw=0.4)
    ax.set_xlim(0.15, 1.02)
    ax.set_ylim(len(rows_) - 0.5, -0.5)
    ax.set_yticks(range(len(rows_)))
    n_of = auc.drop_duplicates("Earthquake").set_index("Earthquake").N
    ax.set_yticklabels([f"{display(e)} ({n_of[e]:,})" if e != "Pooled"
                        else f"Pooled, 22 events ({len(df):,})" for e in rows_])
    ax.set_xlabel(f"AUC, {idx}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2,
              fontsize=6, handlelength=1.2)
    panel(ax, letter, y=1.06)
fig.tight_layout(w_pad=1.5)
save(fig, "Fig7")
