"""Table 3: row-based CV (TimeSeriesSplit 5), year-ahead CV and holdout with the cell-81 pipeline."""
import sys, warnings; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
import c81, rev_common as R

data = c81.prepare_dataset(c81.load_dataset(R.DATA_FILE))
train, test = data[data.Year <= 2012], data[data.Year > 2012]
assert len(train) == 14237 and len(test) == 2090
Xtr, ytr, Xte, yte = train[c81.FEATURES], train[R.TARGET], test[c81.FEATURES], test[R.TARGET]
zoo = c81.make_model_zoo()
out = {"row_cv": {}, "year_cv": {}, "holdout": {}}
# median baseline
for kind, splits in (("row_cv", list(TimeSeriesSplit(5).split(Xtr))), ("year_cv", list(c81.year_block_splits(Xtr, 5)))):
    s = [R.rmse(ytr.iloc[v], np.full(len(v), ytr.iloc[t].median())) for t, v in splits]
    out[kind]["Median (baseline)"] = [float(np.mean(s)), float(np.std(s, ddof=1))]
    out[kind + "_years"] = [sorted(set(Xtr.Year.iloc[v])) for _, v in splits] if kind == "year_cv" else None
out["holdout"]["Median (baseline)"] = R.metrics(yte, np.full(len(yte), ytr.median()))
fitted = {}
for name, est in zoo.items():
    s = []
    for t, v in TimeSeriesSplit(5).split(Xtr):
        s.append(R.rmse(ytr.iloc[v], clone(est).fit(Xtr.iloc[t], ytr.iloc[t]).predict(Xtr.iloc[v])))
    out["row_cv"][name] = [float(np.mean(s)), float(np.std(s, ddof=1))]
    s = []
    for t, v in c81.year_block_splits(Xtr, 5):
        s.append(R.rmse(ytr.iloc[v], clone(est).fit(Xtr.iloc[t], ytr.iloc[t]).predict(Xtr.iloc[v])))
    out["year_cv"][name] = [float(np.mean(s)), float(np.std(s, ddof=1))]
    m = clone(est).fit(Xtr, ytr); fitted[name] = m
    p = m.predict(Xte); out["holdout"][name] = R.metrics(yte, p)
    if name == "Random Forest":
        e2 = (yte.to_numpy() - p) ** 2
        out["rf_top10_share"] = float(np.sort(e2)[-10:].sum() / e2.sum())
    print(name, out["row_cv"][name], out["year_cv"][name], out["holdout"][name], flush=True)
# permutation importance of tuned XGBoost on the holdout (Sect. 3.3)
imp = permutation_importance(fitted["XGBoost (tuned)"], Xte, yte, scoring="neg_root_mean_squared_error",
                             n_repeats=5, random_state=R.SEED, n_jobs=1)
s = pd.Series(imp.importances_mean, index=c81.FEATURES).sort_values(ascending=False)
out["xgb_perm_top"] = {k: float(v) for k, v in s.head(8).items()}
top5 = s.head(5)
out["xgb_top5_tiers"] = {t: float(top5[[f for f in top5.index if R.TIER_OF[f] == t]].sum()) for t in "ABC"}
out["xgb_top5_sum"] = float(top5.sum())
R.save("table3", out)
print("DONE")
