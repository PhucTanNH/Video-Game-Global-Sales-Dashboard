"""Revision analyses (Tables 3-6, importance, conformal) built on the Colab code (cell 81).

Shared pieces: data loading, feature sets (original / rebuilt with gap G / Strict-13),
models, metrics and bootstrap helpers. Every analysis script imports this module.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

import c81  # the Colab notebook's cell 81 (Table 3 pipeline), imported unchanged

ROOT = Path(__file__).resolve().parent
_CANDIDATES = [Path("/content/drive/MyDrive/Data ADY201m/MAIN_DATASET.xlsx"),
               Path("/content/drive/MyDrive/Data ADY201m/ADY201m_enhanced_v2.xlsx"),
               ROOT / "MAIN_DATASET.xlsx", ROOT / "ADY201m_enhanced_v2.xlsx",
               ROOT.parent / "ADY201m_enhanced_v2.xlsx"]
DATA_FILE = next((p for p in _CANDIDATES if p.is_file()), _CANDIDATES[-1])  # repo copy is the fallback
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42
N_JOBS = 2
N_BOOT = 2000
TARGET = "Global_Sales"

CAT = list(c81.CAT_FEATURES)
NUM = list(c81.NUM_FEATURES)
FEATURES = CAT + NUM
assert len(FEATURES) == 27

STRICT_CAT = ["Genre", "Platform", "Platform_Manufacturer", "Platform_Lifecycle_Stage", "ConsoleGen"]
STRICT_NUM = ["Year", "Years_Since_Platform_Launch", "Pub_Prev3Y_Count", "Genre_Prev3Y_Count",
              "Platform_Prev3Y_Count", "SameGenre_Releases_PrevYear", "Is_Sequel", "Prev_Franchise_TitleCount"]
assert len(STRICT_CAT + STRICT_NUM) == 13

TIER_A = ["Genre", "Platform", "Platform_Manufacturer", "Platform_Lifecycle_Stage", "ConsoleGen", "Year",
          "Years_Since_Platform_Launch", "Pub_Prev3Y_Count", "Genre_Prev3Y_Count", "Platform_Prev3Y_Count",
          "SameGenre_Releases_PrevYear", "Platform_Cumulative_Titles"]
TIER_B = ["Platform_Cumulative_Sales", "Pub_Prev3Y_AvgSales", "Genre_Prev3Y_AvgSales", "Platform_Prev3Y_AvgSales",
          "Genre_vs_Market_Avg", "Publisher_MarketShare_Prev3Y", "Genre_Trend_Momentum", "PubGenre_Specialization",
          "GenrePlatform_Fit", "Is_Sequel"]
TIER_C = ["Publisher_Tier", "Prev_Franchise_TitleCount", "Prev_Franchise_MaxSales", "Num_Platforms", "Is_Multiplatform"]
assert sorted(TIER_A + TIER_B + TIER_C) == sorted(FEATURES)
TIER_OF = {**{f: "A" for f in TIER_A}, **{f: "B" for f in TIER_B}, **{f: "C" for f in TIER_C}}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_base() -> pd.DataFrame:
    """Raw workbook rows, validated as in cell 81, sorted by year (stable)."""
    raw = pd.read_excel(DATA_FILE)
    missing = sorted((set(FEATURES) - {"Platform_Cumulative_Titles", "Platform_Cumulative_Sales"}) - set(raw.columns))
    if missing:  # never fill silently
        raise ValueError(f"Workbook is missing required columns: {missing}")
    d = raw.copy()
    d["Year"] = pd.to_numeric(d["Year"], errors="coerce")
    d[TARGET] = pd.to_numeric(d[TARGET], errors="coerce")
    d = d[np.isfinite(d["Year"]) & np.isfinite(d[TARGET])].copy()
    d["Year"] = d["Year"].round().astype(int)
    d[CAT] = d[CAT].fillna("Unknown").astype(str)
    d = d.sort_values("Year", kind="mergesort").reset_index(drop=True)
    assert len(d) == 16327, len(d)
    return d


def platform_cumulative(d: pd.DataFrame, train_end: int) -> pd.DataFrame:
    """Cell-81 platform history: strictly earlier years; rows after train_end get the snapshot at train_end."""
    hist = d[d["Year"] <= train_end]
    py = (hist.groupby(["Platform", "Year"]).agg(t=("Platform", "size"), s=(TARGET, "sum"))
          .reset_index().sort_values(["Platform", "Year"], kind="mergesort"))
    py["Platform_Cumulative_Titles"] = py.groupby("Platform")["t"].cumsum() - py["t"]
    py["Platform_Cumulative_Sales"] = py.groupby("Platform")["s"].cumsum() - py["s"]
    out = d[["Platform", "Year"]].merge(py[["Platform", "Year", "Platform_Cumulative_Titles", "Platform_Cumulative_Sales"]],
                                        on=["Platform", "Year"], how="left")
    out.index = d.index
    snap = hist.groupby("Platform").agg(T=("Platform", "size"), S=(TARGET, "sum"))
    fut = d["Year"] > train_end
    out.loc[fut, "Platform_Cumulative_Titles"] = d.loc[fut, "Platform"].map(snap["T"]).fillna(0).to_numpy()
    out.loc[fut, "Platform_Cumulative_Sales"] = d.loc[fut, "Platform"].map(snap["S"]).fillna(0).to_numpy()
    return out[["Platform_Cumulative_Titles", "Platform_Cumulative_Sales"]]


def original_features(d: pd.DataFrame, train_end: int) -> pd.DataFrame:
    """The 27 original inputs (workbook columns + cell-81 platform history frozen at train_end)."""
    X = d[[c for c in FEATURES if not c.startswith("Platform_Cumulative")]].copy()
    X[["Platform_Cumulative_Titles", "Platform_Cumulative_Sales"]] = platform_cumulative(d, train_end)
    for c in NUM:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X[FEATURES]


# ---- rebuilt inputs (history logic ported from the project repository, vgsales_core/features.py) ----
YEARS = np.arange(1970, 2041)
TIER_MAJOR_RANK, TIER_MID_RANK = 10, 50  # repository rule: rank by cumulative title count


def _key_frame(frame, keys):
    if keys:
        return frame[keys].astype(str)
    return pd.DataFrame({"_all": np.zeros(len(frame), dtype=int).astype(str)}, index=frame.index)


def _pivot(hist, keys, how):
    kf = _key_frame(hist, keys)
    tmp = kf.copy()
    tmp["Year"] = hist["Year"].to_numpy()
    tmp["_y"] = hist[TARGET].to_numpy()
    g = tmp.groupby(list(kf.columns) + ["Year"])["_y"]
    table = {"sum": g.sum, "count": g.size, "max": g.max}[how]()
    return table.unstack("Year").reindex(columns=YEARS).fillna(0.0)


class _Cum:
    def __init__(self, pivot, op="sum"):
        v = pivot.to_numpy(dtype=float)
        cum = np.maximum.accumulate(v, axis=1) if op == "max" else np.cumsum(v, axis=1)
        self.cum = np.vstack([cum, np.zeros((1, cum.shape[1]))])
        self.index = pivot.index

    def _pos(self, q):
        pos = (self.index.get_indexer(pd.MultiIndex.from_frame(q)) if isinstance(self.index, pd.MultiIndex)
               else self.index.get_indexer(q.iloc[:, 0]))
        return np.where(pos < 0, len(self.cum) - 1, pos)

    def upto(self, q, year):
        yi = np.asarray(year, dtype=int) - YEARS[0]
        out = self.cum[self._pos(q), np.clip(yi, 0, len(YEARS) - 1)]
        return np.where(yi >= 0, out, 0.0)

    def window(self, q, lo, hi):
        return self.upto(q, hi) - self.upto(q, np.asarray(lo) - 1)


def _safe_div(a, b, fill):
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.full_like(a, fill, dtype=float)
    np.divide(a, b, out=out, where=b > 0)
    return out


SEQUEL_NUMERAL = re.compile(r"(?<![\w.])(?:[2-9]|1[0-9]|II|III|IV|V|VI|VII|VIII|IX|X)(?![\w.])")


def rebuilt_features(d: pd.DataFrame, gap: int) -> pd.DataFrame:
    """Recompute all 27 inputs from records released in years <= Y-1-gap.

    Changes against the repository version: Num_Platforms / Is_Multiplatform are always
    recomputed (the repository kept the workbook values) and Is_Sequel is recomputed
    (numeral in the title or an earlier franchise title) instead of copied from the workbook.
    Publisher_Tier follows the repository rule (rank by cumulative title count).
    """
    hist = d
    year = d["Year"].to_numpy(int)
    last = year - 1 - gap
    first3 = last - 2
    out = pd.DataFrame(index=d.index)
    for c in ["Genre", "Platform", "Platform_Manufacturer", "Platform_Lifecycle_Stage", "ConsoleGen"]:
        out[c] = d[c].astype(str).to_numpy()
    out["Year"] = year
    out["Years_Since_Platform_Launch"] = pd.to_numeric(d["Years_Since_Platform_Launch"], errors="coerce").to_numpy()

    def wac(keys):
        s = _Cum(_pivot(hist, keys, "sum")).window(_key_frame(d, keys), first3, last)
        c = _Cum(_pivot(hist, keys, "count")).window(_key_frame(d, keys), first3, last)
        return _safe_div(s, c, 0.0), c, s

    pub_avg, pub_cnt, pub_tot = wac(["Publisher"])
    gen_avg, gen_cnt, _ = wac(["Genre"])
    plat_avg, plat_cnt, _ = wac(["Platform"])
    mkt_avg, _, mkt_tot = wac([])
    pg_avg, _, _ = wac(["Publisher", "Genre"])
    gp_avg, _, _ = wac(["Genre", "Platform"])
    gen_s, gen_c = _Cum(_pivot(hist, ["Genre"], "sum")), _Cum(_pivot(hist, ["Genre"], "count"))
    gq = _key_frame(d, ["Genre"])
    gen_prev1 = _safe_div(gen_s.window(gq, last, last), gen_c.window(gq, last, last), 0.0)

    out["Pub_Prev3Y_AvgSales"], out["Pub_Prev3Y_Count"] = pub_avg, pub_cnt
    out["Genre_Prev3Y_AvgSales"], out["Genre_Prev3Y_Count"] = gen_avg, gen_cnt
    out["Platform_Prev3Y_AvgSales"], out["Platform_Prev3Y_Count"] = plat_avg, plat_cnt
    out["Genre_vs_Market_Avg"] = _safe_div(gen_avg, mkt_avg, 0.0)
    out["Publisher_MarketShare_Prev3Y"] = _safe_div(pub_tot, mkt_tot, 0.0)
    out["Genre_Trend_Momentum"] = _safe_div(gen_prev1, gen_avg, 1.0)
    out["PubGenre_Specialization"] = _safe_div(pg_avg, pub_avg, 1.0)
    out["GenrePlatform_Fit"] = _safe_div(gp_avg, gen_avg, 0.0)
    out["SameGenre_Releases_PrevYear"] = gen_c.window(gq, last, last)
    pq = _key_frame(d, ["Platform"])
    out["Platform_Cumulative_Titles"] = _Cum(_pivot(hist, ["Platform"], "count")).upto(pq, last)
    out["Platform_Cumulative_Sales"] = _Cum(_pivot(hist, ["Platform"], "sum")).upto(pq, last)
    fq = _key_frame(d, ["Franchise"])
    out["Prev_Franchise_MaxSales"] = _Cum(_pivot(hist, ["Franchise"], "max"), op="max").upto(fq, last)
    out["Prev_Franchise_TitleCount"] = _Cum(_pivot(hist, ["Franchise"], "count")).upto(fq, last)

    # Publisher tier: rank by cumulative title count visible at the origin (repository rule).
    pcp = _pivot(hist, ["Publisher"], "count")
    cum = pcp.cumsum(axis=1)
    ranks = cum.where(cum > 0).rank(axis=0, ascending=False, method="min").fillna(np.inf)
    rt = np.vstack([ranks.to_numpy(), np.full((1, ranks.shape[1]), np.inf)])
    pos = pcp.index.get_indexer(d["Publisher"].astype(str))
    pos = np.where(pos < 0, len(rt) - 1, pos)
    yi = last - YEARS[0]
    rank = np.where(yi >= 0, rt[pos, np.clip(yi, 0, len(YEARS) - 1)], np.inf)
    out["Publisher_Tier"] = np.where(rank <= TIER_MAJOR_RANK, "Major", np.where(rank <= TIER_MID_RANK, "Mid", "Small"))

    # Platforms of the same title released in years <= Y (simultaneous launches treated as announced).
    fr = d.groupby(["Name", "Platform"], as_index=False)["Year"].min()
    fr[TARGET] = 1.0
    nq = _key_frame(d, ["Name"])
    out["Num_Platforms"] = np.maximum(_Cum(_pivot(fr, ["Name"], "count")).upto(nq, year), 1.0)
    out["Is_Multiplatform"] = (out["Num_Platforms"] > 1).astype(int)

    # Is_Sequel: numeral in the title or an earlier franchise title visible at the origin.
    numeral = d["Name"].astype(str).str.contains(SEQUEL_NUMERAL).to_numpy()
    out["Is_Sequel"] = (numeral | (out["Prev_Franchise_TitleCount"].to_numpy() > 0)).astype(int)
    return out[FEATURES]


def strict13(d: pd.DataFrame) -> pd.DataFrame:
    return rebuilt_features(d, gap=0)[STRICT_CAT + STRICT_NUM]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def split_cols(X):
    cat = [c for c in X.columns if c in CAT]
    num = [c for c in X.columns if c not in CAT]
    return cat, num


def pre(X, dense=False):
    cat, num = split_cols(X)
    return ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense))]), cat),
        ("num", SimpleImputer(strategy="median"), num)], remainder="drop")


def rf(X):
    return c81.LogTargetRegressor(Pipeline([("p", pre(X)), ("m", RandomForestRegressor(
        n_estimators=200, max_depth=10, random_state=SEED, n_jobs=N_JOBS))]))


def hgb(X):
    return c81.LogTargetRegressor(Pipeline([("p", pre(X, dense=True)), ("m", HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=4, random_state=SEED))]))


def xgb(X, **p):
    return c81.LogTargetRegressor(Pipeline([("p", pre(X)), ("m", XGBRegressor(
        objective="reg:squarederror", random_state=SEED, n_jobs=N_JOBS, verbosity=0, **p))]))


def lgbm(X, **p):
    return c81.LogTargetRegressor(Pipeline([("p", pre(X)), ("m", LGBMRegressor(
        random_state=SEED, n_jobs=N_JOBS, verbosity=-1, **p))]))


def cat(X, **p):
    cats, _ = split_cols(X)
    return c81.LogTargetRegressor(CatBoostRegressor(
        loss_function="RMSE", cat_features=tuple(cats), random_seed=SEED, thread_count=N_JOBS,
        verbose=False, allow_writing_files=False, **p))


BUILDERS = {"XGBoost": xgb, "LightGBM": lgbm, "CatBoost": cat}


# ---------------------------------------------------------------------------
# Metrics and bootstrap
# ---------------------------------------------------------------------------
def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def metrics(y, p):
    return {"RMSE": rmse(y, p), "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))}


def boot_idx(n, seed=SEED, B=N_BOOT):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def boot_rmse_ci(y, p, idx):
    y, p = np.asarray(y, float), np.asarray(p, float)
    vals = np.sqrt(((y[idx] - p[idx]) ** 2).mean(axis=1))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def boot_diff_ci(y, p1, p2, idx):
    """CI of RMSE(p1) - RMSE(p2) on the same resamples."""
    y, p1, p2 = (np.asarray(a, float) for a in (y, p1, p2))
    v = np.sqrt(((y[idx] - p1[idx]) ** 2).mean(1)) - np.sqrt(((y[idx] - p2[idx]) ** 2).mean(1))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def median_pred(y_train, n):
    return np.full(n, float(np.median(y_train)))


def pubgenre_median_pred(d_train, d_test):
    """Median of training records with the same publisher and genre; overall median if none."""
    m = d_train.groupby(["Publisher", "Genre"])[TARGET].median()
    keys = pd.MultiIndex.from_frame(d_test[["Publisher", "Genre"]].astype(str))
    m.index = pd.MultiIndex.from_frame(m.index.to_frame().astype(str))
    p = m.reindex(keys).to_numpy()
    return np.where(np.isfinite(p), p, float(d_train[TARGET].median()))


def save(name, obj):
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))
