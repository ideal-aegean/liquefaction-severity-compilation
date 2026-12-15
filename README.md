# A Statistical Framework for CPT-Based Liquefaction Potential Classification and Threshold Definition

### Papathanassiou G., Zampoglou M., Kokkala A., Arkoulaki E., Valkaniotis S., Taftsoglou M.

This repository holds the code behind every table, figure and quoted number in
the paper that is computed from the data. The dataset itself is archived on
Zenodo: 1,708 CPT soundings from 22 earthquakes, with the observed
liquefaction manifestation (yes/no) and, for 1,696 of them, its severity grade
(0-3), together with the liquefaction potential index (LPI) and the
liquefaction severity number (LSN) of each sounding at two probabilities of
liquefaction (PL = 50 % and 16 %).

## Data

The data files are not part of this repository. Download them from Zenodo,
https://doi.org/10.5281/zenodo.XXXXXXX <!-- TODO: Zenodo DOI -->, and place
them in a folder `data/` next to the scripts:

```
data/liquefaction_severity_compilation.csv
data/EQ_List.csv
```

The scripts read them under these names and stop with a message if either is
missing.

`data/liquefaction_severity_compilation.csv`, one row per sounding:

| Column | Content |
|---|---|
| `No` | row number |
| `CPT Name` | sounding identifier |
| `Earthquake` | earthquake name |
| `Mw` | moment magnitude |
| `Liq/No Liq` | observed surface manifestation: 1 yes, 0 no |
| `LPI_0.5`, `LSN_0.5` | LPI and LSN at PL = 50 % |
| `LPI_0.16`, `LSN_0.16` | LPI and LSN at PL = 16 % |
| `Severity Classification from ground truth` | observed severity grade 0-3 (0 = no manifestation); `X` where a manifestation could not be graded (12 soundings) |

`data/EQ_List.csv` gives the epicentre (`Lat`, `Lon`) and date of each
earthquake, for the map of Fig. 1.

The names used in the paper differ from those in the files for five
earthquakes (`Chi Chi` → Chi-Chi, `Kahramanmaras` → Kahramanmaraş,
`Kaikoura` → Kaikōura, `Imperial Valley-06` → Imperial Valley,
`Near East Coast of Honshu` → Fukushima). The code uses the file names
throughout and maps them only for display (`liqstats/data.py`).

## Running

The environment is managed with [uv](https://docs.astral.sh/uv/), which
installs the exact package versions recorded in `pyproject.toml` and
`uv.lock`:

```
uv sync
uv run python run_all.py          # every script, in order (about 40 min)
uv run python run_all.py 02 05    # only the scripts named
uv run python 03_discrimination.py
```

Each script writes its tables and the data behind its figures to `results/`
(CSV) and its figures to `figures/` (`<name>.tif`, 600 dpi, as submitted, and
`<name>.png`, 300 dpi preview). Tables are written as printed in the paper,
counts with thousands separators (1,217); the data behind the figures are
written without them.
Numbers quoted in the text but shown in no table are written to
`results/text_<section>.csv`. Fig. 1 needs an internet connection on the first
run, when cartopy downloads the Natural Earth coastlines and borders it draws.

The figures are set in Arial font, as the journal requires. If Arial is not
installed, matplotlib falls back to another font with a warning: the numbers
are unaffected, but the figures will not match the published ones exactly.

The scripts are deterministic: every bootstrap and permutation test draws from
its own fixed seed, so a rerun on the same package versions reproduces every
number to the last digit.

## Scripts and outputs

### The dataset (Sect. 2): `01_dataset.py`

- **Table 1**: retained soundings, manifestation and non-manifestation cases
  per earthquake → `results/Table1_counts.csv`. The counts before filtering are
  the compilers' record and are not in the dataset.
- **Table 3**: severity grades per earthquake → `results/Table3_grades.csv`.
- **Table 4**: which analyses each earthquake supports (fittable, scorable) →
  `results/Table4_support.csv`.
- **Fig. 1**: map of the earthquakes → `figures/Fig1`; its sites, with
  earthquakes within 0.7° of each other merged into one marker →
  `results/Fig1_sites.csv`.
- **Fig. 2**: soundings per earthquake and grade composition → `figures/Fig2`.
- **Fig. 3**: the earthquakes contributing to each grade → `figures/Fig3`,
  data in `results/Fig3_sources.csv`.
- Numbers in the text → `results/text_dataset.csv`.

### Distributions and correlations (Sect. 4.1-4.3): `02_distributions.py`

- **Table 5**: LPI and LSN by severity grade → `results/Table5_distributions.csv`.
- **Fig. 4**: the same as box plots → `figures/Fig4`.
- **Fig. 5**: Pearson r between LPI and LSN, pooled (95 % cluster-bootstrap
  interval) and within each scorable earthquake (permutation test) →
  `figures/Fig5`, data in `results/Fig5_correlation.csv`.
- **Table 6**: Spearman ρ of LPI and LSN with the grade →
  `results/Table6_spearman.csv`.
- Numbers in the text (zero shares, Kruskal-Wallis tests, pooled r) →
  `results/text_distributions.csv`.

### Discrimination (Sect. 4.4): `03_discrimination.py`

- **Table 7**: AUC, pooled and within each fittable earthquake →
  `results/Table7_auc.csv`; at full precision in `results/Fig7_auc.csv`.
- **Fig. 6**: pooled ROC curves with cluster-bootstrap bands → `figures/Fig6`.
- **Fig. 7**: Table 7 as a dot plot → `figures/Fig7`.

### Thresholds and fragility curves (Sect. 4.5): `04_thresholds.py`

- **Table 8**: event-weighted pooled fits (A1 lognormal fragility, A2 probit on
  the raw index), thresholds with cluster-bootstrap intervals, dispersions and
  Brier scores → `results/Table8_pooled_fits.csv`; at full precision in
  `results/Fig8_pooled_fits.csv`.
- **Fig. 8**: the pooled thresholds → `figures/Fig8`.
- **Fig. 9**: the pooled fragility curves with cluster-bootstrap bands →
  `figures/Fig9`, bands in `results/Fig9_bands.csv`.
- **Fig. 10**: thresholds within each fittable earthquake, with
  sounding-bootstrap intervals → `figures/Fig10`, data in
  `results/Fig10_thresholds_per_event.csv`.
- **Table 9**: Brier scores of the per-earthquake fits →
  `results/Table9_brier_per_event.csv`.
- Numbers in the text → `results/text_thresholds.csv`.

### Severity prediction (Sect. 4.6): `05_severity.py`

- **Table 10**: leave-one-earthquake-out quadratic κ of the four models (LPI
  cutpoints, LSN cutpoints, ordinal and multinomial logistic regression on LPI
  and LSN), training earthquakes capped at K = 25 →
  `results/Table10_loeo_kappa.csv`.
- **Fig. 11**: Table 10 as a dot plot → `figures/Fig11`, data at full precision
  in `results/Fig11_kappa.csv`.
- **Table 11**: within-earthquake κ on Darfield and Chi-Chi →
  `results/Table11_within_event.csv`.
- **Table 12**: LPI cutpoints fitted on all graded soundings →
  `results/Table12_lpi_cutpoints.csv`.
- **Table 13**: the ordinal model fitted on all graded soundings →
  `results/Table13_ordinal.csv`.
- **Fig. 12**: the Table 13 model in the LPI-LSN plane → `figures/Fig12`.
- Numbers in the text (sign stability of the ordinal coefficients) →
  `results/text_severity.csv`.

### The training-weight cap K (Sect. 3.8): `06_ksweep.py`

The leave-one-earthquake-out evaluation of Table 10 repeated for K = ∞, 92,
62, 25 and 4, the comparison behind the choice of K = 25. Not tabulated in
the paper.

- Pooled κ of each model at each K → `results/Ksweep_pooled_kappa.csv`.
- Per K: mean effective training size, Darfield's share of the training
  weight, and the median, interquartile range and range of the eight pooled κ
  → `results/Ksweep_summary.csv`.

## The `liqstats` package

The methods, shared by the scripts:

- `liqstats/data.py`: loading the data files (with a clear error if one is
  missing), earthquake display names, the per-earthquake summary and the
  fittable and scorable rules, event weights.
- `liqstats/stats.py`: cluster and sounding bootstraps, permutation tests of
  correlation, AUC.
- `liqstats/binary.py`: the A1 and A2 fragility fits, thresholds, Brier
  scores, and their bootstraps.
- `liqstats/severity.py`: the four severity models, the κ-tuned decision rule,
  K-capped training weights, leave-one-earthquake-out and within-earthquake
  evaluation, quadratic κ and its bootstrap interval.
- `liqstats/style.py`: figure style and saving.
- `liqstats/output.py`: writing tables and text numbers.
- `liqstats/__init__.py`: marks the folder as a package; holds no code.

## Licence

The code is released under the MIT licence (`LICENSE`). The planned licence
for the dataset on Zenodo is [Creative Commons Attribution 4.0 International
(CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Citation

If you use the data or the code, please cite the paper and the dataset (see
`CITATION.cff`):

- <!-- TODO: paper reference --> [paper reference to be added on publication]
- Dataset: https://doi.org/10.5281/zenodo.XXXXXXX <!-- TODO: Zenodo DOI -->
