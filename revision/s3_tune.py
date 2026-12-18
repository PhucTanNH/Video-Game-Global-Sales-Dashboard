"""Final-period tuning: 20 random configurations per boosting model, scored by year-ahead
validation on 2009-2013 (train on all earlier years), for BOTH the original and the rebuilt (G=2) inputs."""
import sys, warnings, json, time; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import ParameterSampler
import rev_common as R

SPACES = {
    "XGBoost": {"n_estimators": randint(200, 801), "max_depth": randint(3, 9), "learning_rate": loguniform(0.01, 0.2),
                "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.6, 0.4),
                "min_child_weight": loguniform(1, 20), "reg_lambda": loguniform(0.1, 10)},
    "LightGBM": {"n_estimators": randint(200, 801), "num_leaves": randint(15, 128), "learning_rate": loguniform(0.01, 0.2),
                 "min_child_samples": randint(10, 101), "colsample_bytree": uniform(0.6, 0.4),
                 "reg_lambda": loguniform(0.1, 10)},
    "CatBoost": {"iterations": randint(300, 901), "depth": randint(4, 9), "learning_rate": loguniform(0.02, 0.2),
                 "l2_leaf_reg": loguniform(1, 10)},
}
N_ITER = 20
VAL_YEARS = range(2009, 2014)

d = R.load_base()
y = d[R.TARGET].to_numpy()
inputs = {"original": R.original_features(d, 2013), "rebuilt_g2": R.rebuilt_features(d, 2)}
which = sys.argv[1:] or list(SPACES)
res_path = R.RESULTS / "tuning.json"
res = json.loads(res_path.read_text()) if res_path.exists() else {}
for model in which:
    cfgs = list(ParameterSampler(SPACES[model], n_iter=N_ITER, random_state=R.SEED))
    cfgs = [{k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, float) else v) for k, v in c.items()} for c in cfgs]
    for inp, X in inputs.items():
        key = f"{model}|{inp}"
        if key in res and len(res[key]["scores"]) == N_ITER:
            continue
        scores = []
        t0 = time.time()
        for c in cfgs:
            s = []
            for v in VAL_YEARS:
                a, b = (d.Year < v).to_numpy(), (d.Year == v).to_numpy()
                s.append(R.rmse(y[b], R.BUILDERS[model](X, **c).fit(X[a], y[a]).predict(X[b])))
            scores.append([float(np.mean(s)), float(np.std(s, ddof=1))])
        best = int(np.argmin([s[0] for s in scores]))
        res[key] = {"configs": cfgs, "scores": scores, "best": best, "best_params": cfgs[best],
                    "best_cv": scores[best], "seconds": time.time() - t0}
        res_path.write_text(json.dumps(res, indent=2))
        print(key, "best", scores[best], cfgs[best], f"{time.time()-t0:.0f}s", flush=True)
print("DONE")
