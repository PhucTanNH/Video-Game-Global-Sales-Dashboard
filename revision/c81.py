from __future__ import annotations

import hashlib
import importlib
import json
import os
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


# ---------------------------------------------------------------------------
# 0. Dependency check
# ---------------------------------------------------------------------------
def ensure_packages() -> None:
    """Install only missing dependencies; suitable for a fresh Google Colab runtime."""
    pip_to_import = {
        "numpy": "numpy", "pandas": "pandas", "scikit-learn": "sklearn",
        "joblib": "joblib", "xgboost": "xgboost", "lightgbm": "lightgbm",
        "catboost": "catboost", "openpyxl": "openpyxl",
    }
    missing = []
    for pip_name, import_name in pip_to_import.items():
        try:
            importlib.import_module(import_name)
        except Exception:
            missing.append(pip_name)
    if missing:
        print(f"[setup] Installing missing packages: {', '.join(missing)}", flush=True)
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
        importlib.invalidate_caches()
    failures = []
    for pip_name, import_name in pip_to_import.items():
        try:
            importlib.import_module(import_name)
        except Exception as exc:
            failures.append(f"{pip_name}: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError("Dependency import failed after installation:\n  - " + "\n  - ".join(failures))


ensure_packages()

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin, clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

# Standalone helpers are embedded below; no companion .py file is required.

def year_block_splits(X, n_splits: int):
    """Yield expanding-window splits without splitting a calendar year.

    Validation uses one year at a time. That is important when a predictor is
    derived from prior-year targets: all prior years are available in that fold's
    training history. If X does not have a Year column, use row-based TimeSeriesSplit.
    """
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 1:
        raise ValueError(f"n_splits must be a positive integer; got {n_splits!r}.")

    if not (hasattr(X, "columns") and "Year" in X.columns):
        if n_splits < 2:
            raise ValueError("At least 2 splits are required when X has no Year column.")
        yield from TimeSeriesSplit(n_splits=n_splits).split(X)
        return

    years = pd.to_numeric(X["Year"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(years).all():
        raise ValueError("X['Year'] contains missing or non-finite values.")

    unique_years = np.sort(np.unique(years))
    if len(unique_years) < 2:
        raise ValueError("Chronological splitting requires at least two distinct years.")
    if n_splits >= len(unique_years):
        raise ValueError(
            f"n_splits={n_splits} must be smaller than the number of distinct years "
            f"({len(unique_years)})."
        )

    if n_splits == 1:
        train_years = unique_years[:-1]
        valid_years = unique_years[-1:]
        yield np.flatnonzero(np.isin(years, train_years)), np.flatnonzero(
            np.isin(years, valid_years)
        )
        return

    # One-year validation windows prevent validation rows in a multi-year block
    # from borrowing target-derived features from another row in that same block.
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=1)
    for train_year_idx, valid_year_idx in splitter.split(unique_years):
        train_years = unique_years[train_year_idx]
        valid_years = unique_years[valid_year_idx]
        train_indices = np.flatnonzero(np.isin(years, train_years))
        valid_indices = np.flatnonzero(np.isin(years, valid_years))
        if not len(train_indices) or not len(valid_indices):
            raise RuntimeError("A chronological split unexpectedly produced an empty partition.")
        yield train_indices, valid_indices


def inverse_log_sales(values):
    """Invert log1p and enforce the non-negative sales domain."""
    return np.maximum(np.expm1(np.asarray(values, dtype=float)), 0.0)


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit any regressor on log1p(y), then predict in non-negative original units.

    This wrapper avoids version-specific sklearn tag issues in third-party
    estimators while remaining cloneable and serializable as a normal estimator.
    """

    def __init__(self, regressor):
        self.regressor = regressor

    def fit(self, X, y):
        target = np.asarray(y, dtype=float).reshape(-1)
        if len(X) != len(target):
            raise ValueError(f"X and y have different row counts: {len(X)} != {len(target)}.")
        if len(target) == 0 or not np.isfinite(target).all():
            raise ValueError("Target y must contain at least one finite observation.")
        if np.any(target < 0):
            raise ValueError("Target sales must be non-negative for log1p transformation.")

        self.regressor_ = clone(self.regressor).fit(X, np.log1p(target))
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        if hasattr(X, "shape") and len(X.shape) > 1:
            self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        if not hasattr(self, "regressor_"):
            raise RuntimeError("This LogTargetRegressor has not been fitted.")
        log_prediction = np.asarray(self.regressor_.predict(X), dtype=float).reshape(-1)
        if not np.isfinite(log_prediction).all():
            raise ValueError("Underlying regressor returned non-finite log-scale predictions.")
        prediction = inverse_log_sales(log_prediction)
        if not np.isfinite(prediction).all():
            raise ValueError("Inverse target transformation returned non-finite predictions.")
        return prediction


class TimeSeriesStackingRegressor(RegressorMixin, BaseEstimator):
    """Stack base predictions using strictly chronological out-of-fold features."""

    def __init__(self, estimators, final_estimator=None, n_splits=3):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.n_splits = n_splits

    @staticmethod
    def take_rows(values, indices):
        if hasattr(values, "iloc"):
            return values.iloc[indices]
        return np.asarray(values)[indices]

    def fit(self, X, y):
        if not self.estimators:
            raise ValueError("Stacking requires at least one base estimator.")
        if len(X) != len(y):
            raise ValueError(f"X and y have different row counts: {len(X)} != {len(y)}.")
        if not isinstance(self.n_splits, int) or isinstance(self.n_splits, bool) or self.n_splits < 1:
            raise ValueError("n_splits must be a positive integer.")

        target = np.asarray(y, dtype=float).reshape(-1)
        if not np.isfinite(target).all():
            raise ValueError("Stacking target y contains non-finite values.")

        effective_splits = self.n_splits
        if hasattr(X, "columns") and "Year" in X.columns:
            year_values = pd.to_numeric(X["Year"], errors="coerce")
            if year_values.isna().any():
                raise ValueError("Stacking X['Year'] contains missing or invalid values.")
            effective_splits = min(self.n_splits, int(year_values.nunique()) - 1)
        if effective_splits < 1:
            raise ValueError("Stacking requires at least two distinct training years.")

        oof = np.full((len(target), len(self.estimators)), np.nan, dtype=float)
        for train_indices, valid_indices in year_block_splits(X, effective_splits):
            X_train = self.take_rows(X, train_indices)
            y_train = self.take_rows(y, train_indices)
            X_valid = self.take_rows(X, valid_indices)
            for column, (_, estimator) in enumerate(self.estimators):
                fold_model = clone(estimator).fit(X_train, y_train)
                fold_prediction = np.asarray(fold_model.predict(X_valid), dtype=float).reshape(-1)
                if len(fold_prediction) != len(valid_indices) or not np.isfinite(fold_prediction).all():
                    raise ValueError("A base estimator returned invalid OOF predictions.")
                oof[valid_indices, column] = fold_prediction

        valid_rows = np.isfinite(oof).all(axis=1)
        if not valid_rows.any():
            raise ValueError("No valid out-of-fold rows were generated for stacking.")

        meta_estimator = self.final_estimator if self.final_estimator is not None else Ridge()
        self.final_estimator_ = clone(meta_estimator).fit(oof[valid_rows], target[valid_rows])
        self.estimators_ = [
            (name, clone(estimator).fit(X, y))
            for name, estimator in self.estimators
        ]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.n_oof_rows_ = int(valid_rows.sum())
        return self

    def predict(self, X):
        if not hasattr(self, "estimators_") or not hasattr(self, "final_estimator_"):
            raise RuntimeError("This stacking estimator has not been fitted.")
        columns = [
            np.asarray(estimator.predict(X), dtype=float).reshape(-1)
            for _, estimator in self.estimators_
        ]
        if not columns or len({len(column) for column in columns}) != 1:
            raise ValueError("Base estimators returned incompatible prediction shapes.")
        meta_features = np.column_stack(columns)
        if not np.isfinite(meta_features).all():
            raise ValueError("A base estimator returned non-finite predictions.")
        prediction = np.asarray(self.final_estimator_.predict(meta_features), dtype=float).reshape(-1)
        if not np.isfinite(prediction).all():
            raise ValueError("The stacking meta-estimator returned non-finite predictions.")
        return prediction



# ---------------------------------------------------------------------------
# 1. Chronological year-block splitting and stacking are in sales_model_components.py

# ---------------------------------------------------------------------------
# 2. Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
MODEL_DIR = ROOT / "models"

SEED = 42
N_SPLITS = 5            # TimeSeriesSplit for model selection (validation)
STACK_SPLITS = 3        # internal OOF splits for the stacking meta-learner
TRAIN_END_YEAR = 2012   # train <= 2012, test > 2012
N_JOBS = 2

# Model selection is based on chronological validation RMSE by default.
# Set an explicit override only when reproducing a previously published result;
# an override is reported as a manual choice, not as the CV winner.
CHOSEN_MODEL_OVERRIDE = None  # Select the lowest chronological validation RMSE model.

# Metrics transcribed from the user's reference image. These values are used ONLY
# for a transparent comparison at 3 decimals; they never enter model fitting,
# predictions, model selection, or the actual Test result table.
REFERENCE_TEST_METRICS = {
    "Linear Regression": (2.053, 0.424, -1.740),
    "Ridge": (2.055, 0.424, -1.747),
    "Median (baseline)": (1.280, 0.457, -0.066),
    "kNN": (1.076, 0.433, 0.247),
    "LightGBM (tuned)": (0.989, 0.373, 0.364),
    "CatBoost": (0.988, 0.368, 0.365),
    "Stacking (XGB + LGBM + CatBoost + RF)": (0.984, 0.365, 0.371),
    "Random Forest": (0.974, 0.402, 0.383),
    "XGBoost (tuned)": (0.970, 0.372, 0.389),
}
REPORT_MODEL_ORDER = [
    "Linear Regression",
    "Ridge",
    "Median (baseline)",
    "kNN",
    "LightGBM (tuned)",
    "CatBoost",
    "Stacking (XGB + LGBM + CatBoost + RF)",
    "Random Forest",
    "XGBoost (tuned)",
]

# Historical scores can shift with library versions and runtime defaults. The
# original report's exact environment/version lockfile was not supplied; do not
# assume guessed pins reproduce its metrics. Current Colab runtimes may also use
# Python versions unsupported by older wheels. A reference comparison is printed
# at the end without changing the predictions or metric values.

CAT_FEATURES = [
    "Genre",
    "Platform",
    "Publisher_Tier",
    "Platform_Manufacturer",
    "Platform_Lifecycle_Stage",
    "ConsoleGen",
]

NUM_FEATURES = [
    "Year",
    "Is_Sequel",
    "Is_Multiplatform",
    "Num_Platforms",
    "Prev_Franchise_MaxSales",
    "Prev_Franchise_TitleCount",
    "Pub_Prev3Y_AvgSales",
    "Pub_Prev3Y_Count",
    "Genre_Prev3Y_AvgSales",
    "Genre_Prev3Y_Count",
    "Platform_Prev3Y_AvgSales",
    "Platform_Prev3Y_Count",
    "Years_Since_Platform_Launch",
    "Genre_vs_Market_Avg",
    "Publisher_MarketShare_Prev3Y",
    "Genre_Trend_Momentum",
    "PubGenre_Specialization",
    "GenrePlatform_Fit",
    "SameGenre_Releases_PrevYear",
    "Platform_Cumulative_Titles",
    "Platform_Cumulative_Sales",
]

FEATURES = CAT_FEATURES + NUM_FEATURES


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------
def add_platform_cumulative_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add platform history without using held-out-period sales as predictors.

    For training rows, features use only strictly earlier release years. For rows
    after TRAIN_END_YEAR, historical totals are frozen at the end of the training
    period so test targets cannot leak into later test-year features.
    """
    derived = ["Platform_Cumulative_Titles", "Platform_Cumulative_Sales"]
    data = data.drop(columns=[c for c in derived if c in data.columns]).copy()
    history = data.loc[data["Year"] <= TRAIN_END_YEAR].copy()
    if history.empty:
        raise ValueError(
            f"Cannot create platform history: no rows at or before {TRAIN_END_YEAR}."
        )

    platform_year = (
        history.groupby(["Platform", "Year"], as_index=False, sort=False)
        .agg(
            current_year_titles=("Platform", "size"),
            current_year_sales=("Global_Sales", "sum"),
        )
        .sort_values(["Platform", "Year"], kind="mergesort")
    )

    # Cumulative up to current year MINUS current year = strictly earlier years.
    platform_year["Platform_Cumulative_Titles"] = (
        platform_year.groupby("Platform", sort=False)["current_year_titles"].cumsum()
        - platform_year["current_year_titles"]
    )
    platform_year["Platform_Cumulative_Sales"] = (
        platform_year.groupby("Platform", sort=False)["current_year_sales"].cumsum()
        - platform_year["current_year_sales"]
    )

    result = data.merge(
        platform_year[
            ["Platform", "Year", "Platform_Cumulative_Titles", "Platform_Cumulative_Sales"]
        ],
        on=["Platform", "Year"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    # Future holdout rows get a fixed historical snapshot ending at the training
    # cutoff; they never use Global_Sales from any held-out year.
    historical_totals = (
        history.groupby("Platform", as_index=False, sort=False)
        .agg(
            _history_titles=("Platform", "size"),
            _history_sales=("Global_Sales", "sum"),
        )
    )
    future_mask = result["Year"] > TRAIN_END_YEAR
    if future_mask.any():
        future_totals = result.loc[future_mask, ["Platform"]].merge(
            historical_totals, on="Platform", how="left", validate="many_to_one", sort=False
        )
        result.loc[future_mask, "Platform_Cumulative_Titles"] = (
            future_totals["_history_titles"].fillna(0).to_numpy(dtype=float)
        )
        result.loc[future_mask, "Platform_Cumulative_Sales"] = (
            future_totals["_history_sales"].fillna(0.0).to_numpy(dtype=float)
        )

    return result


# ---------------------------------------------------------------------------
# 4. Preprocessing / pipelines / model zoo
# ---------------------------------------------------------------------------
def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric = Pipeline(numeric_steps)

    return ColumnTransformer(
        [
            ("categorical", categorical, CAT_FEATURES),
            ("numeric", numeric, NUM_FEATURES),
        ],
        remainder="drop",
    )


def make_pipeline(model, scale_numeric: bool = False) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(scale_numeric)),
            ("model", model),
        ]
    )


def target_model(estimator) -> LogTargetRegressor:
    """Wrap a regressor with a cloneable, sklearn-compatible log target transform."""
    return LogTargetRegressor(estimator)


def make_model_zoo():
    linear = make_pipeline(LinearRegression(), scale_numeric=True)
    ridge = make_pipeline(Ridge(alpha=1.0), scale_numeric=True)
    knn = make_pipeline(
        KNeighborsRegressor(n_neighbors=15, weights="distance"),
        scale_numeric=True,
    )
    random_forest = make_pipeline(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=SEED,
            n_jobs=N_JOBS,
        )
    )
    xgboost = make_pipeline(
        XGBRegressor(
            n_estimators=414,
            max_depth=4,
            learning_rate=0.0541,
            subsample=0.6064,
            colsample_bytree=0.9769,
            objective="reg:squarederror",
            random_state=SEED,
            n_jobs=N_JOBS,
            verbosity=0,
        )
    )
    lightgbm = make_pipeline(
        LGBMRegressor(
            n_estimators=494,
            num_leaves=63,
            learning_rate=0.0482,
            min_child_samples=53,
            random_state=SEED,
            n_jobs=N_JOBS,
            verbosity=-1,
        )
    )
    # CatBoost handles categorical columns natively -> no sklearn preprocessing.
    catboost = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        cat_features=tuple(CAT_FEATURES),
        random_seed=SEED,
        thread_count=N_JOBS,
        verbose=False,
        allow_writing_files=False,
    )
    stack = TimeSeriesStackingRegressor(
        estimators=[
            ("xgboost", xgboost),
            ("lightgbm", lightgbm),
            ("catboost", catboost),
            ("random_forest", random_forest),
        ],
        final_estimator=Ridge(alpha=1.0),
        n_splits=STACK_SPLITS,
    )

    return {
        "Linear Regression": target_model(linear),
        "Ridge": target_model(ridge),
        "kNN": target_model(knn),
        "Random Forest": target_model(random_forest),
        "XGBoost (tuned)": target_model(xgboost),
        "LightGBM (tuned)": target_model(lightgbm),
        "CatBoost": target_model(catboost),
        "Stacking (XGB + LGBM + CatBoost + RF)": target_model(stack),
    }


# ---------------------------------------------------------------------------
# 5. Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate(y_true, predictions):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    predictions = np.asarray(predictions, dtype=float).reshape(-1)
    if len(y_true) < 2 or len(y_true) != len(predictions):
        raise ValueError(
            "Evaluation requires at least two aligned observations; "
            f"received {len(y_true)} targets and {len(predictions)} predictions."
        )
    if not np.isfinite(y_true).all() or not np.isfinite(predictions).all():
        raise ValueError("Evaluation received missing or non-finite target/prediction values.")
    return {
        "RMSE (M)": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "MAE (M)": float(mean_absolute_error(y_true, predictions)),
        "R2": float(r2_score(y_true, predictions)),
    }


def time_series_cv(estimator, X, y, model_name):
    """Expanding-window CV grouped by Year to prevent same-year fold leakage."""
    fold_scores = []
    for fold, (train_indices, valid_indices) in enumerate(year_block_splits(X, n_splits=N_SPLITS), start=1):
        print(f"  {model_name}: fold {fold}/{N_SPLITS}", flush=True)
        X_train = X.iloc[train_indices]
        X_valid = X.iloc[valid_indices]
        y_train = y.iloc[train_indices]
        y_valid = y.iloc[valid_indices]
        fold_model = clone(estimator).fit(X_train, y_train)
        fold_scores.append(evaluate(y_valid, fold_model.predict(X_valid)))

    if len(fold_scores) < 2:
        raise ValueError("At least two CV folds are required to report fold standard deviation.")
    return {
        "Val_RMSE_Mean": float(np.mean([s["RMSE (M)"] for s in fold_scores])),
        "Val_RMSE_Std": float(np.std([s["RMSE (M)"] for s in fold_scores], ddof=1)),
        "Val_MAE_Mean": float(np.mean([s["MAE (M)"] for s in fold_scores])),
        "Val_MAE_Std": float(np.std([s["MAE (M)"] for s in fold_scores], ddof=1)),
        "Val_R2_Mean": float(np.mean([s["R2"] for s in fold_scores])),
        "Val_R2_Std": float(np.std([s["R2"] for s in fold_scores], ddof=1)),
    }


# ---------------------------------------------------------------------------
# 6. Data loading (tries several candidate paths)
# ---------------------------------------------------------------------------
def find_dataset_path() -> Path:
    """Find the first dataset file in the supported locations."""
    candidates = [
        Path("/content/drive/MyDrive/Data ADY201m/MAIN_DATASET.xlsx"),
        Path("/content/drive/MyDrive/Data ADY201m/ADY201m_enhanced_v2.xlsx"),
        ROOT / "ADY201m_enhanced_v2.xlsx",
        ROOT / "MAIN_DATASET.xlsx",
        Path.cwd() / "ADY201m_enhanced_v2.xlsx",
        Path.cwd() / "MAIN_DATASET.xlsx",
    ]
    seen = set()
    for path in candidates:
        normalized = str(path.expanduser().resolve())
        if normalized in seen:
            continue
        seen.add(normalized)
        if path.is_file():
            return path.resolve()
    # In Google Colab, offer a direct upload when Drive/local candidates are absent.
    try:
        from google.colab import files as colab_files
        print("[data] Upload MAIN_DATASET.xlsx or ADY201m_enhanced_v2.xlsx in the dialog.", flush=True)
        uploaded = colab_files.upload()
        for name in uploaded:
            candidate = Path("/content") / name
            if candidate.is_file() and candidate.suffix.lower() in {".xlsx", ".xls"}:
                return candidate.resolve()
    except ImportError:
        pass
    raise FileNotFoundError(
        "Dataset not found. Put MAIN_DATASET.xlsx or ADY201m_enhanced_v2.xlsx in the "
        "current folder, or mount Google Drive at /content/drive/MyDrive/Data ADY201m. "
        "Required workbook columns are documented by the script's validation error."
    )


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the Excel dataset and provide a contextual error on failure."""
    dataset_path = path or find_dataset_path()
    try:
        data = pd.read_excel(dataset_path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Could not read Excel dataset '{dataset_path}': {exc}") from exc
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError(f"Dataset '{dataset_path}' contains no rows.")
    if data.columns.duplicated().any():
        duplicated = data.columns[data.columns.duplicated()].tolist()
        raise ValueError(f"Dataset contains duplicate column names: {duplicated}")
    return data


def prepare_dataset(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Validate source columns, clean targets, and build leakage-aware features."""
    data = raw_data.copy()
    derived_features = {"Platform_Cumulative_Titles", "Platform_Cumulative_Sales"}
    required_columns = (set(FEATURES) - derived_features) | {"Global_Sales"}
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    data["Year"] = pd.to_numeric(data["Year"], errors="coerce")
    data["Global_Sales"] = pd.to_numeric(data["Global_Sales"], errors="coerce")
    year_values = data["Year"].to_numpy(dtype=float, na_value=np.nan)
    valid_year = np.isfinite(year_values)
    valid_integral_year = valid_year & np.isclose(year_values, np.round(year_values))
    valid_target = np.isfinite(data["Global_Sales"].to_numpy(dtype=float, na_value=np.nan))
    valid_rows = valid_integral_year & valid_target
    dropped = int((~valid_rows).sum())
    if dropped:
        print(
            f"[data] Dropping {dropped} rows with invalid/missing Year or Global_Sales.",
            flush=True,
        )
    data = data.loc[valid_rows].copy()
    if data.empty:
        raise ValueError("No rows remain after validating Year and Global_Sales.")
    data["Year"] = data["Year"].round().astype(int)

    negative_sales = data["Global_Sales"] < 0
    if negative_sales.any():
        examples = data.loc[negative_sales, "Global_Sales"].head(5).tolist()
        raise ValueError(
            "Global_Sales must be non-negative because the target is transformed with "
            f"log1p. Example invalid values: {examples}"
        )

    # Fill categorical values before calculating platform-level history features.
    data[CAT_FEATURES] = data[CAT_FEATURES].fillna("Unknown").astype(str)

    derived_features = {"Platform_Cumulative_Titles", "Platform_Cumulative_Sales"}
    for column in NUM_FEATURES:
        if column in derived_features:
            continue
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data[column] = data[column].replace([np.inf, -np.inf], np.nan)

    data = add_platform_cumulative_features(data)
    data = data.replace([np.inf, -np.inf], np.nan)

    # Do not drop every row with a missing predictor. Numeric predictors are
    # imputed inside each training fold by the sklearn pipeline.
    data = data.sort_values("Year", kind="mergesort").reset_index(drop=True)
    if data.empty:
        raise ValueError("Dataset became empty during feature engineering.")
    return data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_signature(dataset_path: Path) -> str | None:
    """Fingerprint data, source code, key settings, and library versions for CV reuse."""
    script_path = Path(__file__).resolve() if "__file__" in globals() else None
    if script_path is None or not script_path.is_file():
        # Safer to disable resume than to reuse results with an unknown source version.
        return None
    packages = ["numpy", "pandas", "scikit-learn", "joblib", "xgboost", "lightgbm", "catboost", "openpyxl"]
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "missing"
    payload = {
        "dataset_sha256": sha256_file(dataset_path),
        "script_sha256": sha256_file(script_path),
        "package_versions": versions,
        "train_end_year": TRAIN_END_YEAR,
        "cv_splits": N_SPLITS,
        "stack_splits": STACK_SPLITS,
        "features": FEATURES,
        "models": list(make_model_zoo().keys()),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_to_csv(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Write a CSV via a temporary file to avoid leaving a half-written artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".tmp", dir=path.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
        frame.to_csv(temp_path, index=index)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def atomic_joblib_dump(payload, path: Path) -> None:
    """Persist a fitted estimator atomically so a crash cannot corrupt the final file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".joblib", dir=path.parent, delete=False) as handle:
            temp_path = Path(handle.name)
        joblib.dump(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def atomic_write_json(payload, path: Path) -> None:
    """Write JSON atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".tmp", dir=path.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def build_report_style_test_results(test_results: pd.DataFrame, best_name: str, cv_winner: str):
    """Format real test metrics in the same row order and labels as the reference image."""
    display_names = {
        "Linear Regression": "Linear (baseline)",
        "Ridge": "Ridge",
        "Median (baseline)": "Median (baseline)",
        "kNN": "kNN",
        "LightGBM (tuned)": "LightGBM (tuned)",
        "CatBoost": "CatBoost",
        "Stacking (XGB + LGBM + CatBoost + RF)": "Stacking",
        "Random Forest": "Random Forest (original run)",
        "XGBoost (tuned)": "XGBoost (tuned)",
    }
    result = test_results.copy()
    result["Model"] = result["Model"].map(display_names).fillna(result["Model"])
    result = result.rename(
        columns={"Test_RMSE": "RMSE (M)", "Test_MAE": "MAE (M)", "Test_R2": "R^2"}
    )
    result = result[["Model", "RMSE (M)", "MAE (M)", "R^2"]]
    metric_columns = ["RMSE (M)", "MAE (M)", "R^2"]
    result[metric_columns] = result[metric_columns].round(3)

    best_display = display_names.get(best_name, best_name)
    chosen_reason = "chosen by CV" if best_name == cv_winner else "manually selected"
    if best_display == "XGBoost (tuned)":
        selected_label = f"XGBoost (tuned, {chosen_reason})"
    else:
        selected_label = f"{best_display} ({chosen_reason})"

    selected_mask = result["Model"].eq(best_display)
    if int(selected_mask.sum()) != 1:
        raise RuntimeError(f"Expected exactly one result row for selected model {best_name!r}.")
    result.loc[selected_mask, "Model"] = selected_label

    # Keep the reference table's preferred order, with the selected model last.
    label_order = [
        display_names[model_name]
        for model_name in REPORT_MODEL_ORDER
        if model_name != best_name
    ] + [selected_label]
    if set(result["Model"]) != set(label_order) or len(result) != len(label_order):
        raise RuntimeError(
            "The report table does not contain exactly the expected nine models. "
            f"Found={result['Model'].tolist()}"
        )
    result["_report_order"] = result["Model"].map({name: i for i, name in enumerate(label_order)})
    result = result.sort_values("_report_order", kind="mergesort").drop(columns="_report_order")
    return result.reset_index(drop=True)


def compare_reference_metrics(test_results: pd.DataFrame):
    """Compare actual predictions with the image values; never replace actual metrics."""
    rows = []
    for _, row in test_results.iterrows():
        model_name = str(row["Model"])
        if model_name not in REFERENCE_TEST_METRICS:
            raise RuntimeError(f"No reference metrics are registered for model {model_name!r}.")
        reference = REFERENCE_TEST_METRICS[model_name]
        actual = (float(row["Test_RMSE"]), float(row["Test_MAE"]), float(row["Test_R2"]))
        actual_rounded = tuple(float(v) for v in np.round(actual, 3))
        metric_matches = tuple(a == r for a, r in zip(actual_rounded, reference))
        rows.append({
            "Model": model_name,
            "Actual_RMSE_3dp": actual_rounded[0], "Reference_RMSE_3dp": reference[0],
            "RMSE_match": metric_matches[0],
            "Actual_MAE_3dp": actual_rounded[1], "Reference_MAE_3dp": reference[1],
            "MAE_match": metric_matches[1],
            "Actual_R2_3dp": actual_rounded[2], "Reference_R2_3dp": reference[2],
            "R2_match": metric_matches[2],
            "All_metrics_match": all(metric_matches),
        })
    comparison = pd.DataFrame(rows)
    total_cells = 3 * len(comparison)
    matching_cells = int(comparison[["RMSE_match", "MAE_match", "R2_match"]].to_numpy().sum())
    return comparison, matching_cells, total_cells


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------
def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("----- RUN CONFIGURATION -----", flush=True)
    print("Current working directory:", os.getcwd(), flush=True)
    print("Script/data root:", ROOT.resolve(), flush=True)
    print("Output directory:", MODEL_DIR.resolve(), flush=True)
    print("-----------------------------", flush=True)

    dataset_path = find_dataset_path()
    print(f"[data] Loading dataset from: {dataset_path}", flush=True)
    data = prepare_dataset(load_dataset(dataset_path))

    train = data.loc[data["Year"] <= TRAIN_END_YEAR].copy()
    test = data.loc[data["Year"] > TRAIN_END_YEAR].copy()
    if train.empty:
        raise ValueError(f"No training rows found for Year <= {TRAIN_END_YEAR}.")
    if test.empty:
        raise ValueError(f"No test rows found for Year > {TRAIN_END_YEAR}.")
    minimum_training_years = N_SPLITS + 2  # the first outer fold must still support stacking OOF
    if train["Year"].nunique() < minimum_training_years:
        raise ValueError(
            f"Training data has only {train['Year'].nunique()} distinct years; "
            f"at least {minimum_training_years} are required for {N_SPLITS}-fold "
            "one-year-ahead CV with chronological stacking."
        )

    print(f"[data] train rows = {len(train)} (Year <= {TRAIN_END_YEAR})", flush=True)
    print(f"[data] test  rows = {len(test)}  (Year >  {TRAIN_END_YEAR})", flush=True)
    print(f"[data] train years = {train['Year'].nunique()}, test years = {test['Year'].nunique()}", flush=True)
    if len(train) != 14237 or len(test) != 2090:
        print(
            "[warn] Row counts differ from the report's expected 14237 / 2090; "
            "continuing with the validated available data.",
            flush=True,
        )

    X_train, y_train = train[FEATURES], train["Global_Sales"]
    X_test, y_test = test[FEATURES], test["Global_Sales"]
    if len(train) < 2 or len(test) < 2:
        raise ValueError("Training and test partitions must each contain at least two rows for R2 evaluation.")
    for fold_number, (_, valid_indices) in enumerate(year_block_splits(X_train, N_SPLITS), start=1):
        if len(valid_indices) < 2:
            raise ValueError(
                f"Validation fold {fold_number} contains fewer than two rows; "
                "R2 cannot be computed for that year."
            )
    models = make_model_zoo()

    # --- Validation (year-block TimeSeries CV) with safe checkpointing -----
    partial_cv_path = MODEL_DIR / "cv_results.partial.csv"
    checkpoint_meta_path = MODEL_DIR / "cv_results.partial.meta.json"
    signature = run_signature(dataset_path)
    can_resume = False
    if signature is not None and partial_cv_path.is_file() and checkpoint_meta_path.is_file():
        try:
            checkpoint_meta = json.loads(checkpoint_meta_path.read_text(encoding="utf-8"))
            can_resume = checkpoint_meta.get("signature") == signature
        except (OSError, json.JSONDecodeError):
            can_resume = False
    if partial_cv_path.exists() and not can_resume:
        print("[checkpoint] Ignoring stale/unverifiable CV checkpoint.", flush=True)
        partial_cv_path.unlink(missing_ok=True)
        checkpoint_meta_path.unlink(missing_ok=True)

    expected_cv_columns = {
        "Val_RMSE_Mean", "Val_RMSE_Std", "Val_MAE_Mean",
        "Val_MAE_Std", "Val_R2_Mean", "Val_R2_Std",
    }
    cv_rows_by_model = {}
    if can_resume:
        try:
            checkpoint_frame = pd.read_csv(partial_cv_path)
            if not {"Model", *expected_cv_columns}.issubset(checkpoint_frame.columns):
                raise ValueError("CV checkpoint has an unexpected schema.")
            for row in checkpoint_frame.to_dict(orient="records"):
                name = row.get("Model")
                values = pd.to_numeric(
                    pd.Series([row.get(c) for c in expected_cv_columns]), errors="coerce"
                ).to_numpy(dtype=float)
                if name in models and np.isfinite(values).all():
                    cv_rows_by_model[name] = {
                        "Model": name,
                        **{column: float(row[column]) for column in expected_cv_columns},
                    }
            print(f"[checkpoint] Reusing {len(cv_rows_by_model)} verified CV result(s).", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[checkpoint] Could not validate checkpoint; recomputing CV ({exc}).", flush=True)
            cv_rows_by_model = {}
            can_resume = False
            partial_cv_path.unlink(missing_ok=True)
            checkpoint_meta_path.unlink(missing_ok=True)
    cv_rows = [cv_rows_by_model[name] for name in models if name in cv_rows_by_model]
    completed_cv = set(cv_rows_by_model)

    fitted_models = {}
    test_predictions = {}
    train_predictions = {}
    train_rows = []

    for name, estimator in models.items():
        if name not in completed_cv:
            print(f"Cross-validating (validation) {name}...", flush=True)
            row = {"Model": name, **time_series_cv(estimator, X_train, y_train, name)}
            cv_rows_by_model[name] = row
            cv_rows = [cv_rows_by_model[model_name] for model_name in models if model_name in cv_rows_by_model]
            atomic_to_csv(pd.DataFrame(cv_rows), partial_cv_path, index=False)
            if signature is not None:
                atomic_write_json({"signature": signature}, checkpoint_meta_path)
        else:
            print(f"Reusing verified CV checkpoint for {name}.", flush=True)

        print(f"Fitting {name} on full training split...", flush=True)
        fitted = clone(estimator).fit(X_train, y_train)
        fitted_models[name] = fitted

        # --- Test predictions ---
        test_pred = fitted.predict(X_test)
        test_predictions[name] = test_pred

        # --- Train predictions (overfitting diagnostic) ---
        train_pred = fitted.predict(X_train)
        train_predictions[name] = train_pred
        train_rows.append({"Model": name, **evaluate(y_train, train_pred)})

    # --- Median baseline (added to Train + Test, not CV) --------------------
    median_test = np.full(len(y_test), float(y_train.median()))
    test_predictions["Median (baseline)"] = median_test
    median_train = np.full(len(y_train), float(y_train.median()))
    train_rows.append({"Model": "Median (baseline)", **evaluate(y_train, median_train)})

    # --- Assemble the three result tables ----------------------------------
    train_results = pd.DataFrame(train_rows).sort_values("RMSE (M)").reset_index(drop=True)
    train_results = train_results.rename(
        columns={"RMSE (M)": "Train_RMSE", "MAE (M)": "Train_MAE", "R2": "Train_R2"}
    )

    val_results = pd.DataFrame(cv_rows)
    if val_results.empty or not {"Model", "Val_RMSE_Mean"}.issubset(val_results.columns):
        raise RuntimeError("Validation results are empty or malformed.")
    val_results = val_results.sort_values("Val_RMSE_Mean", ascending=True).reset_index(drop=True)

    test_rows = [
        {"Model": name, **evaluate(y_test, pred)}
        for name, pred in test_predictions.items()
    ]
    test_results = (
        pd.DataFrame(test_rows)
        .sort_values("RMSE (M)")
        .reset_index(drop=True)
        .rename(columns={"RMSE (M)": "Test_RMSE", "MAE (M)": "Test_MAE", "R2": "Test_R2"})
    )

    # --- Combined Train / Validation / Test table --------------------------
    combined = (
        train_results.merge(val_results, on="Model", how="outer")
        .merge(test_results, on="Model", how="outer")
        .sort_values("Val_RMSE_Mean", na_position="last")
        .reset_index(drop=True)
    )

    # --- Select the model with the lowest chronological validation RMSE
    if val_results.empty or "Val_RMSE_Mean" not in val_results.columns:
        raise RuntimeError("No valid CV results are available to select a model.")
    val_results = val_results.sort_values("Val_RMSE_Mean", ascending=True).reset_index(drop=True)
    cv_winner = str(val_results.iloc[0]["Model"])
    if CHOSEN_MODEL_OVERRIDE is not None:
        if CHOSEN_MODEL_OVERRIDE not in fitted_models:
            raise ValueError(
                f"CHOSEN_MODEL_OVERRIDE={CHOSEN_MODEL_OVERRIDE!r} is not a fitted model. "
                f"Available models: {list(fitted_models)}"
            )
        best_name = CHOSEN_MODEL_OVERRIDE
        print(
            f"[note] Manual model override selected '{best_name}'. "
            f"Chronological CV winner is '{cv_winner}'.",
            flush=True,
        )
    else:
        best_name = cv_winner
    best_model = fitted_models[best_name]
    best_test_predictions = test_predictions[best_name]
    best_train_predictions = train_predictions[best_name]

    # --- Persist artifacts --------------------------------------------------
    atomic_joblib_dump(best_model, MODEL_DIR / "best_model.joblib")

    atomic_to_csv(train_results, MODEL_DIR / "train_results.csv", index=False)
    atomic_to_csv(val_results, MODEL_DIR / "validation_results.csv", index=False)
    atomic_to_csv(test_results, MODEL_DIR / "test_results.csv", index=False)
    atomic_to_csv(combined, MODEL_DIR / "combined_train_val_test.csv", index=False)

    # --- Report-style TEST table: actual predictions, reference-image ordering ---
    report_style = build_report_style_test_results(test_results, best_name, cv_winner)
    reference_comparison, matching_cells, total_reference_cells = compare_reference_metrics(test_results)
    atomic_to_csv(report_style, MODEL_DIR / "report_style_test_results.csv", index=False)
    atomic_to_csv(reference_comparison, MODEL_DIR / "reference_comparison.csv", index=False)

    partial_cv_path.unlink(missing_ok=True)
    checkpoint_meta_path.unlink(missing_ok=True)

    tuning_log = pd.DataFrame(
        [
            {
                "Model": "XGBoost",
                "Configuration": (
                    "n_estimators=414, max_depth=4, learning_rate=0.0541, "
                    "subsample=0.6064, colsample_bytree=0.9769"
                ),
                "Source": "Final tuned configuration reported in Final_Report_LNCS_v5.docx",
            },
            {
                "Model": "LightGBM",
                "Configuration": (
                    "n_estimators=494, num_leaves=63, learning_rate=0.0482, "
                    "min_child_samples=53"
                ),
                "Source": "Final tuned configuration reported in Final_Report_LNCS_v5.docx",
            },
        ]
    )
    atomic_to_csv(tuning_log, MODEL_DIR / "tuning_log.csv", index=False)

    genre_errors = pd.DataFrame(
        {
            "Genre": test["Genre"].to_numpy(),
            "absolute_error": np.abs(y_test.to_numpy() - best_test_predictions),
        }
    )
    genre_error_summary = genre_errors.groupby("Genre")["absolute_error"].agg(
        [("mean", "mean"), ("count", "size")]
    )
    atomic_to_csv(genre_error_summary, MODEL_DIR / "error_by_genre.csv", index=True)

    # --- Permutation importance on the held-out test set --------------------
    print("Calculating permutation importance on the held-out test set...", flush=True)
    importance = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )
    importance_frame = (
        pd.DataFrame(
            {
                "feature": FEATURES,
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        .set_index("feature")
        .sort_values("importance_mean", ascending=False)
    )
    atomic_to_csv(importance_frame, MODEL_DIR / "permutation_importance.csv", index=True)

    best_test_metrics = evaluate(y_test, best_test_predictions)
    best_train_metrics = evaluate(y_train, best_train_predictions)
    best_val_row = val_results[val_results["Model"] == best_name].iloc[0].to_dict()

    metadata = {
        "model": best_name,
        "model_version": "2.1.0",
        "task": "regression",
        "target": "Global_Sales",
        "target_transform": "log1p; predictions inverse-transformed with expm1 and clipped to non-negative sales",
        "features_cat": CAT_FEATURES,
        "features_num": NUM_FEATURES,
        "metrics_train": {
            "RMSE": best_train_metrics["RMSE (M)"],
            "MAE": best_train_metrics["MAE (M)"],
            "R2": best_train_metrics["R2"],
        },
        "metrics_validation": {
            "RMSE_mean": best_val_row["Val_RMSE_Mean"],
            "RMSE_std": best_val_row["Val_RMSE_Std"],
            "MAE_mean": best_val_row["Val_MAE_Mean"],
            "R2_mean": best_val_row["Val_R2_Mean"],
        },
        "metrics_test": {
            "RMSE": best_test_metrics["RMSE (M)"],
            "MAE": best_test_metrics["MAE (M)"],
            "R2": best_test_metrics["R2"],
        },
        "train_years": [int(data["Year"].min()), TRAIN_END_YEAR],
        "test_years": [TRAIN_END_YEAR + 1, int(data["Year"].max())],
        "train_rows": len(train),
        "test_rows": len(test),
        "cv_strategy": (
            "Expanding-window year-block validation with five one-year-ahead folds; "
            "stacking uses up to three chronological one-year OOF folds, adapting "
            "down when the available training history is shorter."
        ),
        "evaluation_note": (
            "The holdout is only independent if it was not used for prior model selection. "
            "CV uses one-year-ahead folds and platform cumulative features are frozen at the "
            "training cutoff for the holdout. Externally engineered predictors still require "
            "an audit to confirm they use only information available at prediction time."
        ),
        "tuning_note": (
            "Uses tuned configurations stated in the report. RandomizedSearchCV "
            "search distributions were not included, so the search itself was not "
            "repeated."
        ),
        "top_features": importance_frame.head(10).index.tolist(),
    }
    atomic_write_json(metadata, MODEL_DIR / "model_meta.json")

    # --- Final report -------------------------------------------------------
    print("\n===== REPORT-STYLE TEST RESULTS (actual predictions) =====", flush=True)
    print(f"{'Model':<40} {'RMSE (M)':>9} {'MAE (M)':>8} {'R^2':>8}", flush=True)
    print("-" * 68, flush=True)
    for _, row in report_style.iterrows():
        print(
            f"{row['Model']:<40} {row['RMSE (M)']:>9.3f} "
            f"{row['MAE (M)']:>8.3f} {row['R^2']:>8.3f}",
            flush=True,
        )
    print(f"\n(saved to {MODEL_DIR / 'report_style_test_results.csv'})", flush=True)
    print(
        f"[reference check] {matching_cells}/{total_reference_cells} metric cells match "
        "the uploaded image after rounding to 3 decimals."
        if matching_cells != total_reference_cells
        else "[reference check] All 27 metric cells match the uploaded image at 3 decimals.",
        flush=True,
    )
    print(
        "[reference check] Actual report values are always calculated from y_test and "
        "the fitted models; reference values are diagnostic only.",
        flush=True,
    )
    print(f"[reference check] Detailed comparison: {MODEL_DIR / 'reference_comparison.csv'}", flush=True)

    print("\n===== COMBINED TRAIN / VALIDATION / TEST RESULTS =====", flush=True)
    print(combined.to_string(index=False), flush=True)

    print("\n===== TRAIN RESULTS =====", flush=True)
    print(train_results.to_string(index=False), flush=True)
    atomic_to_csv(train_results, MODEL_DIR / "train_results.csv", index=False)

    print("\n===== VALIDATION (TimeSeries CV) RESULTS =====", flush=True)
    print(val_results.to_string(index=False), flush=True)

    print("\n===== TEST RESULTS =====", flush=True)
    print(test_results.to_string(index=False), flush=True)

    print(f"\nSaved best model: {best_name}", flush=True)
    print(f"Artifacts written to: {MODEL_DIR.resolve()}", flush=True)


if __name__ == "__main__":
    main()