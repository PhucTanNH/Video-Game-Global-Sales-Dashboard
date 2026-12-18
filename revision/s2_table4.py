"""Table 4 / Fig. 1: leakage-reduction sensitivity on the holdout (train <= 2012, test >= 2013)."""
import sys, warnings; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import rev_common as R

d = R.load_base()
tr, te = (d.Year <= 2012).to_numpy(), (d.Year >= 2013).to_numpy()
y = d[R.TARGET].to_numpy()
idx = R.boot_idx(te.sum())
sets = {"original": R.original_features(d, 2012), "strict13": R.strict13(d)}
for g in range(4):
    sets[f"g{g}"] = R.rebuilt_features(d, g)

out = {"holdout": {}, "rolling": {}, "paired": {}, "count_only": {}}
preds = {}
med = R.median_pred(y[tr], te.sum()); pgm = R.pubgenre_median_pred(d[tr], d[te])
preds["median"], preds["pubgenre"] = med, pgm
for k, p in (("median", med), ("pubgenre", pgm)):
    out["holdout"][k] = {"RF": R.rmse(y[te], p), "RF_CI": R.boot_rmse_ci(y[te], p, idx)}
for name, X in sets.items():
    prf = R.rf(X).fit(X[tr], y[tr]).predict(X[te])
    pgb = R.hgb(X).fit(X[tr], y[tr]).predict(X[te])
    preds[name] = prf; preds[name + "_gb"] = pgb
    out["holdout"][name] = {"RF": R.rmse(y[te], prf), "RF_CI": R.boot_rmse_ci(y[te], prf, idx),
                            "RF_R2": R.metrics(y[te], prf)["R2"], "GB": R.rmse(y[te], pgb)}
    print(name, out["holdout"][name], flush=True)

# paired differences
P = out["paired"]
P["strict_vs_median"] = R.boot_diff_ci(y[te], preds["median"], preds["strict13"], idx)       # median - strict
P["strict_vs_pubgenre"] = R.boot_diff_ci(y[te], preds["strict13"], preds["pubgenre"], idx)   # strict - pubgenre
for g in range(4):
    P[f"rf_g{g}_minus_original"] = R.boot_diff_ci(y[te], preds[f"g{g}"], preds["original"], idx)
    P[f"gb_g{g}_minus_original"] = R.boot_diff_ci(y[te], preds[f"g{g}_gb"], preds["original_gb"], idx)

# count-based inputs only (rest original): effect of rebuilding counts
COUNTS = ["Pub_Prev3Y_Count", "Genre_Prev3Y_Count", "Platform_Prev3Y_Count", "SameGenre_Releases_PrevYear",
          "Platform_Cumulative_Titles"]
for g in range(1, 4):
    X = sets["original"].copy(); X[COUNTS] = sets[f"g{g}"][COUNTS].to_numpy()
    p = R.rf(X).fit(X[tr], y[tr]).predict(X[te])
    out["count_only"][f"g{g}"] = R.rmse(y[te], p) - out["holdout"]["original"]["RF"]

# rolling origins 2008-2014: train on all earlier years, test on year Y
for name in list(sets) + ["median", "pubgenre"]:
    scores = []
    for Y in range(2008, 2015):
        a, b = (d.Year < Y).to_numpy(), (d.Year == Y).to_numpy()
        if name == "median":
            p = R.median_pred(y[a], b.sum())
        elif name == "pubgenre":
            p = R.pubgenre_median_pred(d[a], d[b])
        else:
            X = R.original_features(d, Y - 1) if name == "original" else sets[name]
            p = R.rf(X).fit(X[a], y[a]).predict(X[b])
        scores.append(R.rmse(y[b], p))
    out["rolling"][name] = [float(np.mean(scores)), float(np.std(scores, ddof=1))]
    print("rolling", name, out["rolling"][name], flush=True)
R.save("table4", out)
np.savez(R.RESULTS / "table4_preds.npz", **preds)
print("DONE")
