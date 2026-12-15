"""Loading the dataset, event names, and the per-event rosters.

`load()` reads `data/liquefaction_severity_compilation.csv` as delivered and
returns one row per CPT sounding:

    event        earthquake name, as in the file with surrounding spaces stripped
    Mw           moment magnitude
    liq          observed surface manifestation: 1 yes, 0 no
    LPI_0.5 ...  LPI and LSN at probability of liquefaction PL = 50 % and 16 %
    grade        observed severity grade 0-3; NaN where the manifestation could
                 not be graded ('X' in the file)

`event` keeps the file's spelling, because the resampling code orders the
earthquakes by name; `display()` gives the name printed in the paper.

The grade refines the binary observation: grade 0 <=> no manifestation and
grades 1-3 <=> manifestation, without exception. `load()` asserts this.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "liquefaction_severity_compilation.csv"
EQ_LIST = ROOT / "data" / "EQ_List.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
ZENODO_DOI = "10.5281/zenodo.XXXXXXX"   # TODO: the dataset's Zenodo DOI

PLS = ["0.5", "0.16"]
PL_LABEL = {"0.5": "50%", "0.16": "16%"}
INDICES = ["LPI", "LSN"]
# (column, index, PL): the order every per-index loop runs in
INDEX_PL = [(f"{i}_{pl}", i, pl) for pl in PLS for i in INDICES]

# Names printed in the paper, where they differ from the file's spelling.
DISPLAY = {
    "Chi Chi": "Chi-Chi",
    "Kahramanmaras": "Kahramanmaraş",
    "Kaikoura": "Kaikōura",
    "Imperial Valley-06": "Imperial Valley",
    "Near East Coast of Honshu": "Fukushima",
}

MIN_MINORITY = 5          # fittable: smaller outcome class has >= 5 soundings
SCORABLE_MIN_GRADES = 2   # scorable: at least two observed grades ...
SCORABLE_MIN_N = 5        # ... among at least five graded soundings


def display(event):
    return DISPLAY.get(event, event)


def require(path):
    """`path`, or a clear error if the data file has not been downloaded."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path.relative_to(ROOT)} not found. The data files are not part "
            f"of this repository: download them from Zenodo "
            f"(https://doi.org/{ZENODO_DOI}) into {path.parent.relative_to(ROOT)}/ "
            f"(see README.md).")
    return path


def load(graded_only=False):
    """The dataset; `graded_only=True` drops the 12 ungraded soundings."""
    raw = pd.read_csv(require(DATA), dtype=str, keep_default_na=False)
    df = pd.DataFrame({
        "cpt": raw["CPT Name"],
        "event": raw["Earthquake"].str.strip(),
        "Mw": pd.to_numeric(raw["Mw"]),
        "liq": pd.to_numeric(raw["Liq/No Liq"]).astype(int),
    })
    for col, _, _ in INDEX_PL:
        df[col] = pd.to_numeric(raw[col])
    df["grade"] = pd.to_numeric(
        raw["Severity Classification from ground truth"].str.strip(),
        errors="coerce")
    assert not df.drop(columns="grade").isna().any().any(), "missing values"
    assert set(df.liq) == {0, 1}
    g = df.dropna(subset=["grade"])
    assert ((g.grade == 0) == (g.liq == 0)).all(), (
        "grade 0 <=> no manifestation does not hold")
    assert set(g.grade) <= {0, 1, 2, 3}
    if graded_only:
        df = df[df.grade.notna()].reset_index(drop=True)
        df["grade"] = df["grade"].astype(int)
    return df


def event_table(df):
    """Per earthquake: soundings, outcomes, graded soundings, roles.

    fittable  both outcomes present among the soundings with a non-zero index,
              the smaller outcome class has >= MIN_MINORITY of them, and the
              index does not separate the two classes perfectly; required
              for every index and PL (they agree on this dataset)
    scorable  >= SCORABLE_MIN_GRADES observed grades among
              >= SCORABLE_MIN_N graded soundings

    Sorted by number of soundings, largest first (ties by name).
    """
    rows = []
    for ev, g in df.groupby("event"):
        graded = g.grade.dropna()
        fit = []
        for col, _, _ in INDEX_PL:
            nz = g[g[col] > 0]
            n1, n0 = int(nz.liq.sum()), int((nz.liq == 0).sum())
            ok = (n1 > 0 and n0 > 0
                  and not nz.loc[nz.liq == 1, col].min()
                  > nz.loc[nz.liq == 0, col].max()
                  and min(n1, n0) >= MIN_MINORITY)
            fit.append(ok)
        assert len(set(fit)) == 1, f"{ev}: fittable status differs by index/PL"
        rows.append(dict(
            event=ev, Mw=g.Mw.iloc[0], N=len(g), n_liq=int(g.liq.sum()),
            n_noliq=int((g.liq == 0).sum()), n_graded=len(graded),
            n_grades=graded.nunique(), fittable=fit[0],
            scorable=bool(graded.nunique() >= SCORABLE_MIN_GRADES
                          and len(graded) >= SCORABLE_MIN_N),
            **{f"grade{k}": int((graded == k).sum()) for k in range(4)}))
    t = pd.DataFrame(rows)
    t["display"] = t.event.map(display)
    return (t.sort_values(["N", "display"], ascending=[False, True],
                          kind="stable").reset_index(drop=True))


def fittable_events(df):
    """Fittable earthquakes, largest first."""
    t = event_table(df)
    return list(t.loc[t.fittable, "event"])


def scorable_events(df):
    """Scorable earthquakes, by number of graded soundings, largest first."""
    t = event_table(df)
    t = t[t.scorable].sort_values("n_graded", ascending=False, kind="stable")
    return list(t.event)


def event_weights(ev):
    """Weights that make every earthquake count equally, summing to len(ev).

    Earthquakes are told apart by name, so an earthquake drawn twice in a
    cluster-bootstrap resample still counts as one.
    """
    ev = np.asarray(ev)
    counts = pd.Series(ev).value_counts()
    w = np.asarray([1.0 / counts[e] for e in ev], dtype=float)
    return w * (len(ev) / w.sum())
