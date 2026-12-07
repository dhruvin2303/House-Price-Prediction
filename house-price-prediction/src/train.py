"""End-to-end training pipeline.

Steps: load -> clean -> EDA plots -> split -> compare models with cross-validation
-> tune the best -> evaluate on held-out test set -> diagnostics -> save model.

Run:  python src/train.py
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from features import RAW_COLUMNS, TARGET, add_features, build_preprocessor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "housing.csv"
FIG = ROOT / "reports" / "figures"
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
SEED = 42


# --------------------------------------------------------------------------- #
# 1. Load + clean
# --------------------------------------------------------------------------- #
def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    n0 = len(df)

    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    df = df[(df[TARGET] > 0) & (df["area_sqft"] > 0)]

    # Remove suspicious listings: log(price per sqft) far from the median of its
    # location group (robust z-score using MAD). Catches data-entry errors that a
    # global price filter misses, e.g. a 4x price on an average-sized rural house.
    ppsf = np.log(df[TARGET] / df["area_sqft"])
    med = ppsf.groupby(df["location"]).transform("median")
    mad = (ppsf - med).abs().groupby(df["location"]).transform("median")
    robust_z = 0.6745 * (ppsf - med) / mad.replace(0, np.nan)
    df = df[robust_z.abs() <= 5]

    print(f"Cleaning: {n0:,} -> {len(df):,} rows "
          f"({n0 - len(df):,} duplicates/outliers/invalid removed)")
    print("Missing values per column (kept, imputed inside the pipeline):")
    print(df.isna().sum()[df.isna().sum() > 0].to_string(), "\n")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. EDA
# --------------------------------------------------------------------------- #
def run_eda(df: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(df[TARGET], bins=50, color="#4C78A8")
    ax[0].set_title("Price distribution")
    ax[0].set_xlabel("Price")
    ax[1].hist(np.log1p(df[TARGET]), bins=50, color="#59A14F")
    ax[1].set_title("log(Price) - closer to normal")
    ax[1].set_xlabel("log(1 + price)")
    fig.tight_layout()
    fig.savefig(FIG / "01_price_distribution.png", dpi=130)
    plt.close(fig)

    num = df.select_dtypes("number")
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(FIG / "02_correlation_heatmap.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].scatter(df["area_sqft"], df[TARGET], s=5, alpha=0.3)
    ax[0].set(title="Price vs area", xlabel="area (sqft)", ylabel="price")
    ax[1].scatter(df["age_years"], df[TARGET], s=5, alpha=0.3, color="#E15759")
    ax[1].set(title="Price vs age", xlabel="age (years)")
    df.boxplot(column=TARGET, by="location", ax=ax[2], grid=False)
    ax[2].set(title="Price by location", xlabel="")
    plt.suptitle("")
    fig.tight_layout()
    fig.savefig(FIG / "03_key_relationships.png", dpi=130)
    plt.close(fig)

    print("Summary statistics:")
    print(df.describe().T[["mean", "std", "min", "50%", "max"]].round(1).to_string(), "\n")


# --------------------------------------------------------------------------- #
# 3. Models
# --------------------------------------------------------------------------- #
def make_model(estimator) -> TransformedTargetRegressor:
    """Preprocessing + estimator, predicting log(price) and converting back."""
    pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def candidates() -> dict:
    return {
        "LinearRegression": make_model(LinearRegression()),
        "Ridge": make_model(Ridge(alpha=1.0)),
        "RandomForest": make_model(
            RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED)
        ),
        "GradientBoosting": make_model(GradientBoostingRegressor(random_state=SEED)),
    }


PARAM_GRIDS = {
    "GradientBoosting": {
        "regressor__model__n_estimators": [200, 300, 500],
        "regressor__model__learning_rate": [0.03, 0.05, 0.1],
        "regressor__model__max_depth": [2, 3, 4],
        "regressor__model__subsample": [0.7, 0.85, 1.0],
        "regressor__model__min_samples_leaf": [1, 5, 10],
    },
    "RandomForest": {
        "regressor__model__n_estimators": [200, 400],
        "regressor__model__max_depth": [None, 10, 20],
        "regressor__model__min_samples_leaf": [1, 2, 5],
        "regressor__model__max_features": [0.5, 0.8, 1.0],
    },
    "Ridge": {"regressor__model__alpha": [0.01, 0.1, 1, 10, 100]},
    "LinearRegression": {},
}


def compare_models(X_train, y_train) -> pd.DataFrame:
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in candidates().items():
        res = cross_validate(
            model, X_train, y_train, cv=cv,
            scoring={"r2": "r2", "mae": "neg_mean_absolute_error",
                     "rmse": "neg_root_mean_squared_error"},
            n_jobs=1,
        )
        rows.append({
            "model": name,
            "cv_r2": res["test_r2"].mean(),
            "cv_mae": -res["test_mae"].mean(),
            "cv_rmse": -res["test_rmse"].mean(),
        })
        print(f"  {name:<18} R2={rows[-1]['cv_r2']:.4f}  "
              f"MAE={rows[-1]['cv_mae']:,.0f}  RMSE={rows[-1]['cv_rmse']:,.0f}")
    return pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)


def tune(best_name, X_train, y_train):
    grid = PARAM_GRIDS.get(best_name, {})
    base = candidates()[best_name]
    if not grid:
        return base.fit(X_train, y_train), {}
    search = RandomizedSearchCV(
        base, grid, n_iter=15, cv=3,
        scoring="neg_root_mean_squared_error",
        random_state=SEED, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    params = {k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()}
    print(f"  Best params: {params}")
    return search.best_estimator_, params


# --------------------------------------------------------------------------- #
# 4. Evaluation + diagnostics
# --------------------------------------------------------------------------- #
def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "r2": float(r2_score(y, pred)),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mape_pct": float(mean_absolute_percentage_error(y, pred) * 100),
    }


def diagnostics(model, X_test, y_test) -> None:
    pred = model.predict(X_test)
    resid = y_test - pred

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].scatter(y_test, pred, s=6, alpha=0.4)
    lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax[0].plot(lim, lim, "r--", lw=1)
    ax[0].set(title="Actual vs predicted", xlabel="Actual", ylabel="Predicted")
    ax[1].scatter(pred, resid, s=6, alpha=0.4, color="#E15759")
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set(title="Residuals vs predicted", xlabel="Predicted", ylabel="Residual")
    ax[2].hist(resid, bins=50, color="#59A14F")
    ax[2].set(title="Residual distribution", xlabel="Residual")
    fig.tight_layout()
    fig.savefig(FIG / "04_model_diagnostics.png", dpi=130)
    plt.close(fig)

    imp = permutation_importance(
        model, X_test, y_test, n_repeats=8, random_state=SEED,
        scoring="neg_root_mean_squared_error", n_jobs=1,
    )
    s = pd.Series(imp.importances_mean, index=X_test.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    s.plot.barh(ax=ax, color="#4C78A8")
    ax.set(title="Permutation importance (RMSE increase when shuffled)", xlabel="RMSE increase")
    fig.tight_layout()
    fig.savefig(FIG / "05_feature_importance.png", dpi=130)
    plt.close(fig)
    print("\nFeature importance (top):")
    print(s.sort_values(ascending=False).round(0).to_string())


# --------------------------------------------------------------------------- #
def main() -> None:
    if not DATA.exists():
        raise SystemExit(f"{DATA} not found. Run: python src/generate_data.py")

    df = load_and_clean(DATA)
    run_eda(df)

    X = add_features(df[RAW_COLUMNS])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    print(f"Train: {len(X_train):,}  Test: {len(X_test):,}\n")

    print("5-fold cross-validation on training set:")
    comparison = compare_models(X_train, y_train)
    best_name = comparison.loc[0, "model"]
    print(f"\nBest model by CV RMSE: {best_name}\nTuning...")
    model, best_params = tune(best_name, X_train, y_train)

    train_m = evaluate(model, X_train, y_train)
    test_m = evaluate(model, X_test, y_test)
    print(f"\nTrain: R2={train_m['r2']:.4f}  MAE={train_m['mae']:,.0f}")
    print(f"Test : R2={test_m['r2']:.4f}  MAE={test_m['mae']:,.0f}  "
          f"RMSE={test_m['rmse']:,.0f}  MAPE={test_m['mape_pct']:.2f}%")

    diagnostics(model, X_test, y_test)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    comparison.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    with open(ROOT / "reports" / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "best_params": best_params,
                   "train": train_m, "test": test_m}, f, indent=2, default=str)
    print(f"\nSaved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
