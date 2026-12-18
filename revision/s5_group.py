"""Table 6: ungrouped vs title-grouped splits, now including the tuned boosting models (Reviewer 3)."""
import sys, warnings, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np
import rev_common as R

d = R.load_base()
y = d[R.TARGET].to_numpy()
first = d.groupby("Name")["Year"].transform("min").to_numpy()
tuning = json.loads((R.RESULTS / "tuning.json").read_text())
g2 = R.rebuilt_features(d, 2)
out = {}
for cut in (2012, 2013):
    period = "holdout" if cut == 2012 else "final"
    X_by = {"original": R.original_features(d, cut), "rebuilt_g2": g2}
    splits = {"ungrouped": ((d.Year <= cut).to_numpy(), (d.Year > cut).to_numpy()),
              "grouped": (first <= cut, first > cut)}
    later = ((d.Year > cut).to_numpy()) & (first <= cut)  # later versions of earlier titles
    out[period] = {"n_test": {k: int(v[1].sum()) for k, v in splits.items()},
                   "later_versions": int(later.sum()), "later_titles": int(d.loc[later, "Name"].nunique())}
    for split, (a, b) in splits.items():
        r = out[period].setdefault(split, {})
        r["median"] = R.rmse(y[b], R.median_pred(y[a], b.sum()))
        for inp, X in X_by.items():
            for name, mk in (("RF", R.rf), ("GB", R.hgb)):
                m = mk(X).fit(X[a], y[a]); p = m.predict(X[b])
                r[f"{name}|{inp}"] = R.rmse(y[b], p)
                if split == "ungrouped" and name == "RF":
                    pl = m.predict(X[later])
                    out[period][f"later_rmse_RF|{inp}"] = R.rmse(y[later], pl)
            for model in ("CatBoost", "LightGBM", "XGBoost"):
                params = tuning[f"{model}|{inp}"]["best_params"]
                r[f"{model}|{inp}"] = R.rmse(y[b], R.BUILDERS[model](X, **params).fit(X[a], y[a]).predict(X[b]))
        print(period, split, {k: round(v, 3) for k, v in r.items()}, flush=True)
R.save("table6", out)
print("DONE")
