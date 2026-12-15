"""The dataset: Table 1 (retained counts), Tables 3-4, Figs. 1-3.

Table 1's counts before filtering (available soundings, soundings deeper than
15 m) are the compilers' record and are not in the dataset; this script
reproduces the columns that are: soundings retained, manifestation and
non-manifestation cases per earthquake.
"""
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from liqstats.data import EQ_LIST, display, event_table, load, require
from liqstats.output import TextNumbers, write_table
from liqstats.style import BLUE, CYAN, GRADE, GREEN, GREY, MM, PURPLE, RED, \
    W, YELLOW, panel, save

df = load()
ev = event_table(df)
txt = TextNumbers("dataset")
N, N_GRADED = len(df), int(ev.n_graded.sum())
DAR = ev.set_index("event").loc["Darfield"]

# ── Table 1: retained soundings and outcomes per earthquake ────────────────
t1 = pd.DataFrame({"Earthquake": ev.display, "Mw": ev.Mw.map(lambda v: f"{v:g}"),
                   "Retained": ev.N, "Liquefaction": ev.n_liq,
                   "Non-liquefaction": ev.n_noliq})
t1.loc[len(t1)] = ["Total", "", N, int(df.liq.sum()), int((df.liq == 0).sum())]
write_table(t1, "Table1_counts")

# ── Table 3: severity grades of the manifestation cases ────────────────────
t3 = pd.DataFrame({"Earthquake": ev.display, "N": ev.N,
                   "Grade 1": ev.grade1, "Grade 2": ev.grade2,
                   "Grade 3": ev.grade3, "Ungraded": ev.N - ev.n_graded})
t3.loc[len(t3)] = ["Total", *t3.iloc[:, 1:].sum().tolist()]
write_table(t3, "Table3_grades")

# ── Table 4: what each earthquake supports ─────────────────────────────────
t4 = pd.DataFrame({
    "Earthquake": ev.display, "N": ev.N,
    "Minority class": np.minimum(ev.n_liq, ev.n_noliq),
    "N graded": ev.n_graded, "Grades present": ev.n_grades,
    "Fittable": np.where(ev.fittable, "Yes", "-"),
    "Scorable": np.where(ev.scorable, "Yes", "-")})
fit, sco = ev[ev.fittable], ev[ev.scorable]
t4.loc[len(t4)] = ["Total", N, "", N_GRADED, "",
                   f"{len(fit)} events, {fit.N.sum():,} soundings",
                   f"{len(sco)} events, {sco.n_graded.sum():,} graded"]
write_table(t4, "Table4_support")

# ── numbers quoted in the text ──────────────────────────────────────────────
pct = lambda a, b: round(100 * a / b, 1)                       # noqa: E731
others = ev[ev.event != "Darfield"]
txt.add("Soundings / earthquakes", f"{N:,} / {len(ev)}")
txt.add("Manifestation / non-manifestation cases",
        f"{int(df.liq.sum())} ({pct(df.liq.sum(), N)}%) / "
        f"{int((df.liq == 0).sum())} ({pct((df.liq == 0).sum(), N)}%)")
txt.add("Graded / ungraded soundings", f"{N_GRADED:,} / {N - N_GRADED}")
txt.add("Darfield share of all soundings (%)", pct(DAR.N, N))
txt.add("Manifestation rate (%): Darfield",
        pct(DAR.n_liq, DAR.N))
txt.add("Manifestation rate (%): the other 21 earthquakes",
        pct(others.n_liq.sum(), others.N.sum()))
for _, r in others.iterrows():
    txt.add(f"Manifestation rate (%): {r.display}", pct(r.n_liq, r.N))
txt.add("Darfield share of all graded soundings (%)", pct(DAR.n_graded, N_GRADED))
for k in range(4):
    txt.add(f"Darfield share of grade {k} (%)",
            pct(DAR[f"grade{k}"], ev[f"grade{k}"].sum()))
cc = ev.set_index("event").loc["Chi Chi"]
txt.add("Chi-Chi grade 1 / graded", f"{cc.grade1} / {cc.n_graded}")
txt.write()

# ── Fig. 1: geographic distribution ────────────────────────────────────────
# Earthquakes whose epicentres lie within 0.7 deg (great circle) of an
# earthquake already placed share its marker, which is anchored on the
# largest of them and sized by their summed soundings.
MERGE_DEG = 0.7
NAME_MAP = {"Darfield/Canterbury": "Darfield",
            "Fukushima - Near East Coast of Honshu": "Near East Coast of Honshu",
            "Kahramanmaras - Pazarcik": "Kahramanmaras"}
eq = pd.read_csv(require(EQ_LIST))
eq["event"] = eq["Name"].str.strip().map(lambda s: NAME_MAP.get(s, s))
assert set(eq.event) == set(ev.event), (
    "EQ_List.csv and liquefaction_severity_compilation.csv events differ")
pe = ev.merge(eq[["event", "Lat", "Lon"]], on="event")


def gc_deg(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


sites = []
for _, r in pe.iterrows():                                # largest first
    for s in sites:
        if any(gc_deg(r.Lat, r.Lon, m.Lat, m.Lon) <= MERGE_DEG
               for m in s["members"]):
            s["members"].append(r)
            break
    else:
        sites.append({"members": [r]})
rows = []
for s in sites:
    m = pd.DataFrame(s["members"])
    lab = (display(m.event.iloc[0]) if len(m) == 1 else
           ", ".join(m.display) if len(m) == 2 else
           f"{display(m.event.iloc[0])} region ({len(m)} events)")
    rows.append(dict(label=lab, events="; ".join(m.display), lat=m.Lat.iloc[0],
                     lon=m.Lon.iloc[0], N=int(m.N.sum())))
sites = pd.DataFrame(rows).sort_values("N", ascending=False, kind="stable")
assert sites.N.sum() == N
write_table(sites, "Fig1_sites")

fig = plt.figure(figsize=(W, 66 * MM))
ax = plt.axes(projection=ccrs.Robinson(central_longitude=150))
ax.set_global()
ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#EEEEEE", lw=0)
ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="white", lw=0)
ax.add_feature(cfeature.COASTLINE.with_scale("110m"), edgecolor="#999999",
               linewidth=0.3)
ax.spines["geo"].set_linewidth(0.4)
size = lambda n: 6 + 9 * np.sqrt(n)                            # noqa: E731
ax.scatter(sites.lon, sites.lat, s=size(sites.N), facecolor=BLUE,
           edgecolor="black", linewidth=0.4, alpha=0.75,
           transform=ccrs.PlateCarree(), zorder=5)
off = {  # label offsets in points (dx, dy, ha)
    "Darfield": (14, -10, "left"), "Kaikōura": (14, 2, "left"),
    "Edgecumbe": (12, 10, "left"), "Loma Prieta": (12, 6, "left"),
    "Northridge, San Fernando": (12, -4, "left"),
    "Imperial Valley region (6 events)": (10, -14, "left"),
    "Nisqually": (10, 6, "left"), "Chi-Chi": (-8, -4, "right"),
    "Kobe": (14, -17, "left"), "Fukushima": (14, -6, "left"),
    "Tohoku-oki": (14, 6, "left"), "Tangshan": (-12, 4, "right"),
    "Kahramanmaraş": (10, -8, "left"), "Kocaeli": (6, 12, "left"),
    "Damasi": (-8, -9, "right"), "Emilia": (-8, 5, "right"),
}
for _, r in sites.iterrows():
    dx, dy, ha = off.get(r.label, (5, 3, "left"))
    ax.annotate(f"{r.label} ({r.N:,})", xy=(r.lon, r.lat),
                xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                xytext=(dx, dy), textcoords="offset points", fontsize=5.5,
                ha=ha, va="center", zorder=6,
                arrowprops=dict(arrowstyle="-", lw=0.3, color="#555555",
                                shrinkA=0, shrinkB=2))
for n in (10, 100, 1000):
    ax.scatter([], [], s=size(n), facecolor=BLUE, edgecolor="black",
               linewidth=0.4, alpha=0.75, label=f"{n:,}")
ax.legend(title="Soundings", loc="lower left", fontsize=5.5, title_fontsize=6,
          borderpad=0.4, labelspacing=0.9, bbox_to_anchor=(0.0, 0.02))
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
save(fig, "Fig1")

# ── Fig. 2: soundings per earthquake and their grade composition ───────────
x = np.arange(len(ev))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 105 * MM), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.25]})
a1.bar(x, ev.N, color="#777777", width=0.7)
a1.set_yscale("log")
a1.set_ylim(0.8, 3000)
a1.set_ylabel("Soundings")
for xi, n in zip(x, ev.N):
    a1.text(xi, n * 1.15, f"{n}", ha="center", va="bottom", fontsize=5.5)
panel(a1, "a")
graded = ev.n_graded.replace(0, np.nan)
bottom = np.zeros(len(ev))
for k in range(4):
    v = (ev[f"grade{k}"] / graded * 100).fillna(0).to_numpy()
    a2.bar(x, v, bottom=bottom, color=GRADE[k], width=0.7, edgecolor="black",
           linewidth=0.3, label=f"Grade {k}")
    bottom += v
for xi, g in zip(x, ev.n_graded):
    if g == 0:
        a2.text(xi, 50, "not graded", rotation=90, ha="center", va="center",
                fontsize=5.5)
a2.set_ylim(0, 100)
a2.set_ylabel("Share of graded soundings (%)")
a2.set_xticks(x)
a2.set_xticklabels(ev.display, rotation=90, fontsize=6)
a2.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13),
          handlelength=1.2, columnspacing=1.2)
panel(a2, "b", y=1.03)
fig.tight_layout(h_pad=1.2)
save(fig, "Fig2")

# ── Fig. 3: which earthquakes each grade comes from ────────────────────────
# Darfield and the five next-largest earthquakes by graded soundings, the
# rest pooled; segment shares are rounded to 0.1 %.
named = ["Darfield"] + list(ev[ev.event != "Darfield"]
                            .sort_values("n_graded", ascending=False,
                                         kind="stable").event[:5])
named = [e for e in ev.event if e in named]               # in Table 3 order
rest = ev[~ev.event.isin(named)]
src = []
for k in range(4):
    tot = ev[f"grade{k}"].sum()
    for e in named:
        src.append(dict(grade=k, source=display(e), n_grade=tot,
                        pct=round(100 * DAR[f"grade{k}"] / tot, 1) if e == "Darfield"
                        else round(100 * ev.set_index("event").loc[e, f"grade{k}"]
                                   / tot, 1)))
    src.append(dict(grade=k, source="Other events", n_grade=tot,
                    pct=round(100 * rest[f"grade{k}"].sum() / tot, 1)))
src = pd.DataFrame(src)
write_table(src, "Fig3_sources")
evs = [display(e) for e in named] + ["Other events"]
ev_c = [BLUE, CYAN, GREEN, YELLOW, RED, PURPLE, GREY]
ev_h = ["", "", "////", "", "\\\\\\\\", "", "...."]
fig, ax = plt.subplots(figsize=(W, 50 * MM))
for k in range(4):
    s = src[src.grade == k].set_index("source").reindex(evs)
    left = 0.0
    for e, c, h in zip(evs, ev_c, ev_h):
        v = float(s.loc[e, "pct"])
        ax.barh(3 - k, v, left=left, color=c, hatch=h, edgecolor="black",
                linewidth=0.3, height=0.62, label=e if k == 0 else None)
        if v >= 7:
            ax.text(left + v / 2, 3 - k, f"{v:.0f}", ha="center", va="center",
                    fontsize=5.5, bbox=dict(boxstyle="round,pad=0.12",
                                            fc="white", ec="none", alpha=0.85))
        left += v
    ax.text(101, 3 - k, f"n = {int(s.n_grade.iloc[0])}", va="center",
            fontsize=6)
ax.axvline(pct(DAR.n_graded, N_GRADED), color="black", ls="--", lw=0.6)
ax.set_yticks(range(4))
ax.set_yticklabels([f"Grade {k}" for k in (3, 2, 1, 0)])
ax.set_xlim(0, 100)
ax.set_xlabel("Share of the grade's soundings (%)")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32),
          handlelength=1.4, columnspacing=1.0, fontsize=6)
fig.tight_layout()
save(fig, "Fig3")
