"""Split-conformal prediction intervals: fit <= 2012, calibrate on 2013, evaluate on 2014+."""
import sys, warnings, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np
from sklearn.base import clone
import c81, rev_common as R


def q_conformal(y, p, alpha):
    s = np.sort(np.abs(np.log1p(y) - np.log1p(p)))
    n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[min(k, n) - 1])


def interval(p, q):
    return np.maximum(0, np.exp(np.log1p(p) - q) - 1), np.exp(np.log1p(p) + q) - 1


out = {}
# (a) tuned XGBoost of Table 3 on the original inputs (cell-81 data and pipeline)
data = c81.prepare_dataset(c81.load_dataset(R.DATA_FILE))
tr, cal, te = data.Year <= 2012, data.Year == 2013, data.Year >= 2014
m = clone(c81.make_model_zoo()["XGBoost (tuned)"]).fit(data.loc[tr, c81.FEATURES], data.loc[tr, R.TARGET])
runs = {"xgb_original": (data.loc[cal, R.TARGET].to_numpy(), m.predict(data.loc[cal, c81.FEATURES]),
                         data.loc[te, R.TARGET].to_numpy(), m.predict(data.loc[te, c81.FEATURES]))}
hold = data.Year >= 2013
mae_hold = float(np.mean(np.abs(data.loc[hold, R.TARGET].to_numpy() - m.predict(data.loc[hold, c81.FEATURES]))))
# (b) the tuned final-period models on the rebuilt G=2 inputs (refitted on <= 2012)
d = R.load_base(); y = d[R.TARGET].to_numpy(); X = R.rebuilt_features(d, 2)
tuning = json.loads((R.RESULTS / "tuning.json").read_text())
a, c, t = (d.Year <= 2012).to_numpy(), (d.Year == 2013).to_numpy(), (d.Year >= 2014).to_numpy()
for model in ("XGBoost", "CatBoost"):
    mc = R.BUILDERS[model](X, **tuning[f"{model}|rebuilt_g2"]["best_params"]).fit(X[a], y[a])
    runs[f"{model.lower()}_rebuilt_g2"] = (y[c], mc.predict(X[c]), y[t], mc.predict(X[t]))
for name, (yc, pc, yt, pt) in runs.items():
    r = {"n_cal": int(len(yc)), "n_test": int(len(yt))}
    for nominal in (0.90, 0.95):
        q = q_conformal(yc, pc, 1 - nominal); lo, hi = interval(pt, q)
        r[str(nominal)] = {"q": q, "coverage": float(np.mean((yt >= lo) & (yt <= hi))),
                           "mean_width": float(np.mean(hi - lo)), "median_width": float(np.median(hi - lo)),
                           "below": float(np.mean(pt - lo)), "above": float(np.mean(hi - pt))}
    out[name] = r
yt, pt = runs["xgb_original"][2], runs["xgb_original"][3]
half = 1.96 * mae_hold
out["symmetric"] = {"holdout_mae": mae_hold, "half_width": half,
                    "coverage": float(np.mean(np.abs(yt - pt) <= half)),
                    "neg_lower_share": float(np.mean(pt - half < 0)), "median_forecast": float(np.median(pt))}
R.save("conformal", out)
print(json.dumps(out, indent=1))
