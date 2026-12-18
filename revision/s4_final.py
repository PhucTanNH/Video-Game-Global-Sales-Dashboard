"""Table 5: final-period evaluation (train <= 2013, test >= 2014) and Sect. 3.2 permutation importance."""
import sys, warnings, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
import rev_common as R

d = R.load_base()
tr, te = (d.Year <= 2013).to_numpy(), (d.Year >= 2014).to_numpy()
assert te.sum() == 1544
y = d[R.TARGET].to_numpy(); yt = y[te]
idx = R.boot_idx(te.sum())
tuning = json.loads((R.RESULTS / "tuning.json").read_text())
sets = {"original": R.original_features(d, 2013)}
for g in (1, 2, 3):
    sets[f"g{g}"] = R.rebuilt_features(d, g)
P = {"median": R.median_pred(y[tr], te.sum()), "pubgenre": R.pubgenre_median_pred(d[tr], d[te])}
models = {}
for name, X in sets.items():
    m = R.rf(X).fit(X[tr], y[tr]); models["rf_" + name] = (m, X)
    P["rf_" + name] = m.predict(X[te])
    P["gb_" + name] = R.hgb(X).fit(X[tr], y[tr]).predict(X[te])
for model in ("CatBoost", "LightGBM", "XGBoost"):
    for inp, X in (("original", sets["original"]), ("rebuilt_g2", sets["g2"])):
        params = tuning[f"{model}|{inp}"]["best_params"]
        P[f"{model}|{inp}"] = R.BUILDERS[model](X, **params).fit(X[tr], y[tr]).predict(X[te])
        print(model, inp, R.rmse(yt, P[f"{model}|{inp}"]), flush=True)

out = {"rmse": {k: R.rmse(yt, p) for k, p in P.items()},
       "ci": {k: R.boot_rmse_ci(yt, p, idx) for k, p in P.items()},
       "r2": {k: R.metrics(yt, p)["R2"] for k, p in P.items()}, "paired": {}}
D = out["paired"]
for k in P:
    if k != "median":
        D[f"{k} - median"] = R.boot_diff_ci(yt, P[k], P["median"], idx)
for inp in ("original", "rebuilt_g2"):
    for a, b in (("CatBoost", "LightGBM"), ("CatBoost", "XGBoost"), ("LightGBM", "XGBoost")):
        D[f"{a}|{inp} - {b}|{inp}"] = R.boot_diff_ci(yt, P[f"{a}|{inp}"], P[f"{b}|{inp}"], idx)
for m in ("CatBoost", "LightGBM", "XGBoost"):
    D[f"{m}|rebuilt_g2 - {m}|original"] = R.boot_diff_ci(yt, P[f"{m}|rebuilt_g2"], P[f"{m}|original"], idx)
for g in (1, 2, 3):
    for f in ("rf", "gb"):
        D[f"{f}_g{g} - {f}_original"] = R.boot_diff_ci(yt, P[f"{f}_g{g}"], P[f"{f}_original"], idx)
# paired point differences for tuned models
out["diff_point"] = {k: None for k in D}
for k in D:
    a, b = k.split(" - ")
    out["diff_point"][k] = R.rmse(yt, P[a]) - R.rmse(yt, P[b])

# Sect. 3.2: permutation importance of the Random Forest on the final period (10 repeats)
out["importance"] = {}
for name in ("original", "g2"):
    m, X = models["rf_" + name]
    imp = permutation_importance(m, X[te], yt, scoring="neg_root_mean_squared_error", n_repeats=10,
                                 random_state=R.SEED, n_jobs=1)
    s = pd.DataFrame({"mean": imp.importances_mean, "sd": imp.importances_std}, index=X.columns).sort_values("mean", ascending=False)
    out["importance"][name] = {k: [float(r["mean"]), float(r["sd"])] for k, r in s.head(8).iterrows()}
    for f in ("Prev_Franchise_MaxSales", "Prev_Franchise_TitleCount"):
        out["importance"][name][f] = [float(s.loc[f, "mean"]), float(s.loc[f, "sd"])]
R.save("table5", out)
np.savez(R.RESULTS / "table5_preds.npz", **{k.replace("|", "__"): v for k, v in P.items()})
print("DONE")
