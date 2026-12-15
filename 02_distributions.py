"""Index distributions and correlations: Table 5, Fig. 4, Fig. 5, Table 6.

All on the 1,696 graded soundings.

  Table 5  distribution of LPI and LSN by severity grade, both PLs
  Fig. 4   the same as box plots
  Fig. 5   Pearson r between LPI and LSN, pooled (95 % cluster-bootstrap
           interval) and within each scorable earthquake (permutation test)
  Table 6  Spearman rho of LPI and LSN with the grade, within each scorable
           earthquake (permutation test) and pooled (cluster-bootstrap interval)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

from liqstats.data import INDEX_PL, INDICES, PL_LABEL, PLS, display, load, \
    scorable_events
from liqstats.output import TextNumbers, write_table
from liqstats.stats import cluster_corr_ci, perm_corr_p, rng_for, stars
from liqstats.style import GRADE, IDX_C, MM, W, panel, save

df = load(graded_only=True)
EV = df.event.to_numpy()
SCOR = scorable_events(df)
txt = TextNumbers("distributions")
f2 = "{:.2f}".format

# ── Table 5: distributions by grade ────────────────────────────────────────
groups = [(str(k), df.grade == k) for k in range(4)] + [("1-3", df.grade > 0)]
rows = []
for idx in INDICES:
    for lab, m in groups:
        row = {"Index": idx, "Grade": f"{lab} ({int(m.sum())})"}
        for pl in PLS:
            v = df.loc[m, f"{idx}_{pl}"]
            t = PL_LABEL[pl]
            row[f"Mean ± SD ({t})"] = f"{v.mean():.2f} ± {v.std():.2f}"
            row[f"Median ({t})"] = f2(v.median())
            row[f"Max ({t})"] = f2(v.max())
            row[f"Zeros ({t})"] = int((v == 0).sum())
        rows.append(row)
write_table(pd.DataFrame(rows), "Table5_distributions")
for col, idx, pl in INDEX_PL:
    txt.add(f"Zero share (%) of {idx}, PL = {PL_LABEL[pl]}",
            round(100 * (df[col] == 0).mean(), 1))

# ── Fig. 4: box plots by grade ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(W, 85 * MM))
for i, (ax, (idx, pl)) in enumerate(zip(
        axes.flatten(), [(i, p) for i in INDICES for p in PLS])):
    col = f"{idx}_{pl}"
    cap = float(np.percentile(df[col], 99))
    data = [df.loc[df.grade == k, col].to_numpy() for k in range(4)]
    above = sum(int((d > cap).sum()) for d in data)
    txt.add(f"Fig. 4: soundings above the 99th percentile, {idx} "
            f"PL = {PL_LABEL[pl]}", above)
    bp = ax.boxplot([np.minimum(d, cap) for d in data], widths=0.55,
                    patch_artist=True, showfliers=True,
                    medianprops=dict(color="black", lw=0.9),
                    whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5),
                    flierprops=dict(marker="o", ms=1.2, mfc="#666666",
                                    mec="none", alpha=0.5))
    for patch, c in zip(bp["boxes"], GRADE):
        patch.set_facecolor(c)
        patch.set_linewidth(0.5)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(["0", "1", "2", "3"])
    ax.set_ylim(bottom=0, top=cap * 1.05)
    ax.set_ylabel(idx)
    ax.text(0.0, 1.03, f"{idx}, PL = {PL_LABEL[pl]}", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=6.5)
    if i >= 2:
        ax.set_xlabel("Observed severity grade")
    panel(ax, "abcd"[i])
fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.11,
                    hspace=0.45, wspace=0.32)
save(fig, "Fig4")

# ── Fig. 5: Pearson r between LPI and LSN ──────────────────────────────────
rows = []
for pl in PLS:
    x, y = df[f"LPI_{pl}"].to_numpy(), df[f"LSN_{pl}"].to_numpy()
    lo, hi = cluster_corr_ci(x, y, EV, rng_for("r_ci", "LPI-LSN", pl))
    rows.append(dict(Earthquake="Pooled", N=len(df), PL=PL_LABEL[pl],
                     r=np.corrcoef(x, y)[0, 1], ci_lo=lo, ci_hi=hi,
                     perm_p=np.nan, stars=""))
    txt.add(f"Pooled Pearson r(LPI, LSN), PL = {PL_LABEL[pl]}",
            f"{rows[-1]['r']:.2f} [{lo:.2f}, {hi:.2f}]")
    for ev in SCOR:
        m = EV == ev
        p = perm_corr_p(x[m], y[m], rng_for("r_perm", "LPI-LSN", pl, ev))
        rows.append(dict(Earthquake=display(ev), N=int(m.sum()),
                         PL=PL_LABEL[pl], r=np.corrcoef(x[m], y[m])[0, 1],
                         ci_lo=np.nan, ci_hi=np.nan, perm_p=p, stars=stars(p)))
r5 = pd.DataFrame(rows)
write_table(r5, "Fig5_correlation")

order = ["Pooled"] + [display(e) for e in SCOR]
n_of = r5.drop_duplicates("Earthquake").set_index("Earthquake").N
fig, ax = plt.subplots(figsize=(W, 78 * MM))
for pl, mk, mfc, dy in (("50%", "o", IDX_C["LPI"], -0.15),
                        ("16%", "s", "white", 0.15)):
    g = r5[r5.PL == pl].set_index("Earthquake").loc[order]
    yy = np.arange(len(order)) + dy
    ax.plot(g.r, yy, mk, ms=3.4, mfc=mfc, mec=IDX_C["LPI"], mew=0.8, ls="none",
            label=f"PL = {pl}")
    ax.plot([g.ci_lo.iloc[0], g.ci_hi.iloc[0]], [yy[0], yy[0]],
            color=IDX_C["LPI"], lw=0.8)
# r per row as text, with stars (within-event permutation test); the pooled
# row carries its cluster-bootstrap interval on a second line
COLS = (("50%", 1.08), ("16%", 1.40))
for i, e in enumerate(order):
    g = r5[r5.Earthquake == e].set_index("PL")
    for t, xx in COLS:
        tr = ax.get_yaxis_transform()
        if e == "Pooled":
            ax.text(xx, i - 0.17, f"{g.r[t]:.2f}", transform=tr, ha="left",
                    va="center", fontsize=6)
            ax.text(xx, i + 0.25, f"[{g.ci_lo[t]:.2f}, {g.ci_hi[t]:.2f}]",
                    transform=tr, ha="left", va="center", fontsize=5.5)
        else:
            ax.text(xx, i, f"{g.r[t]:.2f}{g.stars[t]}", transform=tr,
                    ha="left", va="center", fontsize=6)
for t, xx in (("PL = 50%", COLS[0][1]), ("PL = 16%", COLS[1][1])):
    ax.text(xx, -1.0, t, transform=ax.get_yaxis_transform(), ha="left",
            va="center", fontsize=6, fontweight="bold")
ax.axvline(0, color="#777777", ls=":", lw=0.6)
ax.axhline(0.5, color="#BBBBBB", lw=0.4)
ax.set_xlim(-0.2, 1.03)
ax.set_ylim(len(order) - 0.5, -1.5)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{e} ({int(n_of[e]):,})" for e in order])
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Pearson r between LPI and LSN")
ax.legend(loc="lower left", fontsize=6, handlelength=1.2)
fig.subplots_adjust(left=0.25, right=0.66, top=0.97, bottom=0.11)
save(fig, "Fig5")

# ── Table 6: Spearman rho with the grade ───────────────────────────────────
pooled, kw = {}, {}
for col, idx, pl in INDEX_PL:
    rho = spearmanr(df[col], df.grade).statistic
    lo, hi = cluster_corr_ci(df[col], df.grade, EV,
                             rng_for("rho_ci", idx, pl), spearman=True)
    pooled[col] = f"{rho:.2f} [{lo:.2f}, {hi:.2f}]"
    kw[col] = kruskal(*[df.loc[df.grade == k, col] for k in range(4)])
    txt.add(f"Kruskal-Wallis H (3 df), {idx} PL = {PL_LABEL[pl]}",
            f"{kw[col].statistic:.1f} (p = {kw[col].pvalue:.1e})")
cols = [f"{i}_{p}" for i in INDICES for p in PLS]
rows = []
for ev in SCOR:
    s = df[EV == ev]
    row = {"Earthquake": display(ev), "n": len(s),
           "Grades": s.grade.nunique()}
    for col in cols:
        idx, pl = col.split("_")
        rho = spearmanr(s[col], s.grade).statistic
        p = perm_corr_p(s[col], s.grade, rng_for("rho_perm", idx, pl, ev),
                        rank=True)
        row[f"{idx} ({PL_LABEL[pl]})"] = f"{rho:.2f}{stars(p)}"
    rows.append(row)
rows.append({"Earthquake": "Pooled (cluster 95% CI)", "n": len(df),
             "Grades": df.grade.nunique(),
             **{f"{c.split('_')[0]} ({PL_LABEL[c.split('_')[1]]})": pooled[c]
                for c in cols}})
write_table(pd.DataFrame(rows), "Table6_spearman")
txt.write()
