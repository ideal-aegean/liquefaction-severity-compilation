"""The training-weight cap K: why the paper uses K = 25 (supplementary).

Darfield holds 1,217 of the 1,696 graded soundings. Unweighted, a model
trained across earthquakes is mostly a Darfield model; capping every
earthquake's total training weight at K soundings (w = min(1, K / n_e))
trades that dominance against effective sample size. This script repeats the
leave-one-earthquake-out evaluation of Table 10 for five caps:

    K = inf (no cap), 92, 62, 25, 4

For each cap it reports the pooled out-of-earthquake kappa (all 21 graded
earthquakes) of the eight configurations of Table 10 (four models x two PLs),
the Kish effective sample size of the training weights, and Darfield's share
of the training weight, both averaged over the 21 folds (Darfield's share is 0
on its own fold).

Outputs: results/Ksweep_pooled_kappa.csv (one row per cap x model x PL) and
results/Ksweep_summary.csv (one row per cap: mean training ESS, Darfield share,
and median, IQR and range of the eight pooled kappas). Not a manuscript table.
"""
import numpy as np
import pandas as pd

from liqstats.data import PL_LABEL, PLS, load
from liqstats.output import write_table
from liqstats.severity import MODELS, cap_weights, kish_ess, loeo, \
    quadratic_kappa

CAPS = [("K_inf", np.inf), ("K92", 92.0), ("K62", 62.0), ("K25", 25.0),
        ("K4", 4.0)]
DARFIELD = "Darfield"

df = load(graded_only=True)
EV, Y = df.event.to_numpy(), df.grade.to_numpy()
EVENTS = sorted(pd.unique(EV))

kappas, summary = [], []
for arm, K in CAPS:
    ess, dmass = [], []
    for ev in EVENTS:
        w = cap_weights(EV[EV != ev], K)
        ess.append(kish_ess(w))
        dmass.append(w[EV[EV != ev] == DARFIELD].sum() / w.sum())
    k_arm = []
    for pl in PLS:
        for m, _, _ in MODELS:
            k = quadratic_kappa(Y, loeo(df, m, pl, K))
            k_arm.append(k)
            kappas.append(dict(cap=arm, K=K, model=m, PL=PL_LABEL[pl],
                               pooled_kappa=k))
    k_arm = np.array(k_arm)
    q1, q3 = np.percentile(k_arm, [25, 75])
    summary.append(dict(cap=arm, K=K, mean_training_ess=np.mean(ess),
                        darfield_share_pct=100 * np.mean(dmass),
                        median_kappa=np.median(k_arm), iqr_kappa=q3 - q1,
                        range_kappa=k_arm.max() - k_arm.min(),
                        min_kappa=k_arm.min(), max_kappa=k_arm.max()))
    print(f"  {arm}: done")

write_table(pd.DataFrame(kappas), "Ksweep_pooled_kappa")
write_table(pd.DataFrame(summary), "Ksweep_summary")
print(pd.DataFrame(summary).round(3).to_string(index=False))
