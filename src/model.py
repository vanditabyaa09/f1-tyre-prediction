"""Step 5: train and evaluate lap-time models.

Models (all predict LapDelta, lap time relative to the driver's race average)
    Baseline      every lap = the driver's average pace (predicts 0)
    Linear        fixed-effects linear model: fuel + per-compound wear + track temp.
                  Its coefficients are the headline numbers (s per lap of wear).
    Linear + circuit wear
                  adds an extra wear rate per circuit, ridge-shrunk towards 0.
                  Bahrain wears tyres ~3x faster than Jeddah; one global rate
                  made the strategy simulator favour too few stops there.
    Boosted       Linear + circuit wear + gradient-boosted trees on what the
                  lines miss: tyre "cliffs", temperature effects.

Evaluation
    Predictions are centred within each driver-race, exactly like the target,
    so the score measures how well a model predicts how lap time *changes*
    through a race - what strategy comparison needs - not a driver's base pace.
    Splits are always by race (a race is never in both train and test):
      * 5-fold GroupKFold over the 41 races
      * season hold-out: train on 2023, test on 2024

Usage:
    python -m src.model     # data/features.parquet -> models/, figures/, metrics
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from src.features import COMPOUNDS, DRIVER_RACE, FE_COLUMNS, GROUP, TARGET, within

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

LINEAR_COLS = FE_COLUMNS + ["TrackTempDelta"]
TREE_NUMERIC = ["TyreLife", "FuelLoad", "TrackTemp", "TrackTempDelta"]
TREE_CATEGORICAL = ["Compound", "Location"]


# ----------------------------------------------------------------------- models

class Baseline:
    name = "Baseline (driver average)"

    def fit(self, df: pd.DataFrame) -> "Baseline":
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(df))


class LinearFE:
    """Fixed-effects least squares: centre X and y within each driver-race, then fit.

    With circuit_wear=True it also learns an extra wear rate per circuit
    (TyreLife x circuit). These are ridge-penalised towards 0, so a circuit with
    little data stays close to the global rate, and an unseen circuit gets
    exactly the global rate.
    """

    name = "Linear (fuel + wear)"
    CIRCUIT_NAME = "Linear + circuit wear"

    def __init__(self, cols: list[str] = LINEAR_COLS, circuit_wear: bool = False,
                 ridge: float = 1e5):   # 1e5 chosen by 5-fold race CV over 1e3..1e6
        self.cols = cols
        self.circuit_wear = circuit_wear
        self.ridge = ridge
        self.name = self.CIRCUIT_NAME if circuit_wear else LinearFE.name

    def _design(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.cols].astype(float).copy()
        if self.circuit_wear:
            for loc in self.circuits_:
                X[f"Wear_{loc}"] = df["TyreLife"].astype(float) * (df["Location"] == loc)
        return X

    def fit(self, df: pd.DataFrame) -> "LinearFE":
        self.circuits_ = sorted(df["Location"].unique()) if self.circuit_wear else []
        X = self._design(df)
        Xw = (X - X.groupby([df[c] for c in DRIVER_RACE]).transform("mean")).to_numpy()
        y = (df[TARGET] - df.groupby(DRIVER_RACE)[TARGET].transform("mean")).to_numpy()
        if self.circuit_wear:            # ridge on the circuit terms only (row augmentation)
            n_pen = len(self.circuits_)
            pen = np.zeros((n_pen, Xw.shape[1]))
            pen[:, len(self.cols):] = np.sqrt(self.ridge) * np.eye(n_pen)
            Xw, y = np.vstack([Xw, pen]), np.concatenate([y, np.zeros(n_pen)])
        self.coef_ = pd.Series(np.linalg.lstsq(Xw, y, rcond=None)[0], index=X.columns)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Uncentred contribution of the features (driver baseline not included)."""
        return self._design(df).to_numpy() @ self.coef_.to_numpy()

    def wear_rates(self, location: str | None = None) -> dict[str, float]:
        extra = float(self.coef_.get(f"Wear_{location}", 0.0)) if location else 0.0
        return {c: float(self.coef_[f"TyreLife_{c.title()}"]) + extra for c in COMPOUNDS}

    def circuit_extra_wear(self) -> pd.Series:
        w = self.coef_.filter(like="Wear_")
        return w.rename(lambda c: c.removeprefix("Wear_")).sort_values(ascending=False)


def tree_frame(df: pd.DataFrame, locations: list[str]) -> pd.DataFrame:
    X = df[TREE_NUMERIC].astype(float).copy()
    X["Compound"] = pd.Categorical(df["Compound"], categories=COMPOUNDS)
    seen = df["Location"].where(df["Location"].isin(locations))           # unseen circuit -> missing
    X["Location"] = pd.Categorical(seen, categories=locations)
    return X


class BoostedFE:
    """Linear model with circuit wear + gradient boosting on its within-race residuals."""
    name = "Linear + boosted trees"

    def __init__(self, random_state: int = 0, **gbm_params):
        params = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                      min_samples_leaf=100, l2_regularization=1.0)
        params.update(gbm_params)
        self.gbm = HistGradientBoostingRegressor(random_state=random_state,
                                                 categorical_features="from_dtype", **params)
        self.linear = LinearFE(circuit_wear=True)

    def fit(self, df: pd.DataFrame) -> "BoostedFE":
        self.linear.fit(df)
        self.locations_ = sorted(df["Location"].unique())
        lin = pd.Series(self.linear.predict(df), index=df.index)
        lin_centred = lin - lin.groupby([df[c] for c in DRIVER_RACE]).transform("mean")
        residual = df[TARGET] - lin_centred
        self.gbm.fit(tree_frame(df, self.locations_), residual)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.linear.predict(df) + self.gbm.predict(tree_frame(df, self.locations_))


def make_models() -> list:
    return [Baseline(), LinearFE(), LinearFE(circuit_wear=True), BoostedFE()]


# ------------------------------------------------------------------- evaluation

def centre(pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    p = pd.Series(pred, index=df.index)
    return (p - p.groupby([df[c] for c in DRIVER_RACE]).transform("mean")).to_numpy()


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {"MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}


def race_splits(df: pd.DataFrame, n_splits: int = 5):
    yield from GroupKFold(n_splits=n_splits).split(df, groups=df[GROUP])


def season_split(df: pd.DataFrame, train_year: int = 2023, test_year: int = 2024):
    idx = np.arange(len(df))
    yield idx[(df["Year"] == train_year).to_numpy()], idx[(df["Year"] == test_year).to_numpy()]


def evaluate(df: pd.DataFrame, splits, models_factory=make_models) -> pd.DataFrame:
    """Score every model on every split. Returns one row per (model, fold)."""
    df = df.reset_index(drop=True)
    rows = []
    for fold, (tr, te) in enumerate(splits):
        train, test = df.iloc[tr], df.iloc[te]
        assert not set(train[GROUP]) & set(test[GROUP]), "a race leaked into both sets"
        for model in models_factory():
            model.fit(train)
            pred = centre(model.predict(test), test)
            rows.append({"model": model.name, "fold": fold, "test_laps": len(test),
                         **score(test[TARGET].to_numpy(), pred)})
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    order = [m.name for m in make_models()]
    out = results.groupby("model")[["MAE", "RMSE", "R2"]].mean().loc[order]
    base = out.loc[Baseline.name, "MAE"]
    out["MAE vs baseline"] = (out["MAE"] / base - 1).map(lambda v: f"{v:+.0%}")
    return out


def mae_by_compound(df: pd.DataFrame, splits) -> pd.DataFrame:
    """Out-of-fold MAE of the boosted model, per compound."""
    df = df.reset_index(drop=True)
    pred = np.full(len(df), np.nan)
    for tr, te in splits:
        m = BoostedFE().fit(df.iloc[tr])
        pred[te] = centre(m.predict(df.iloc[te]), df.iloc[te])
    err = np.abs(pred - df[TARGET].to_numpy())
    return pd.DataFrame({"Compound": df["Compound"], "AbsError": err}).groupby(
        "Compound")["AbsError"].agg(MAE="mean", laps="size").loc[COMPOUNDS]


# -------------------------------------------------------------------- curves

MIN_CURVE_LAPS = 30   # fewer laps than this on a compound: no curve for it


def degradation_curves(model, df: pd.DataFrame) -> pd.DataFrame:
    """Predicted effect of tyre age alone, per compound (fuel and temperature held fixed).

    Averaged over every race in df, relative to the same compound at age 1.
    Each curve stops at the age 95% of that compound's laps fall under, so it
    never extrapolates past what the data covers. A compound with fewer than
    MIN_CURVE_LAPS laps in df gets no curve.
    """
    rows = []
    races = df.drop_duplicates(GROUP)
    for comp in COMPOUNDS:
        ages = df.loc[df["Compound"] == comp, "TyreLife"]
        if len(ages) < MIN_CURVE_LAPS:       # e.g. no Softs raced at Monza 2023
            continue
        max_age = int(ages.quantile(0.95))
        for age in range(1, max_age + 1):
            grid = races.copy()
            grid["Compound"] = comp
            grid["TyreLife"] = float(age)
            for c in COMPOUNDS:
                grid[f"Is{c.title()}"] = float(c == comp)
                grid[f"TyreLife_{c.title()}"] = float(age) * (c == comp)
            grid["FuelLoad"] = 0.5
            grid["TrackTempDelta"] = 0.0
            rows.append({"Compound": comp, "TyreLife": age, "Pred": model.predict(grid).mean()})
    curves = pd.DataFrame(rows)
    curves["Delta"] = curves["Pred"] - curves.groupby("Compound")["Pred"].transform("first")
    return curves


def plot_results(cv: pd.DataFrame, curves: pd.DataFrame, linear: LinearFE):
    from src import plots
    import matplotlib.pyplot as plt

    # Model comparison: MAE per model, 5-fold by race
    summary = summarise(cv)
    fig1, ax = plt.subplots(figsize=(7.5, 3.2))
    colors = ["#BBBBBB", "#A9C0DE", "#7A9CC6", "#3A7CC8"]
    ax.barh(range(len(summary)), summary["MAE"], color=colors, height=0.55)
    for i, (name, row) in enumerate(summary.iterrows()):
        ax.text(row["MAE"] + 0.005, i, f"{row['MAE']:.3f} s  ({row['MAE vs baseline']})",
                va="center", fontsize=9, color=plots.INK)
    ax.set_yticks(range(len(summary)), summary.index)
    ax.invert_yaxis()
    ax.set_xlim(0, summary["MAE"].max() * 1.35)
    ax.set_xlabel("Mean absolute error on unseen races (s per lap)", color=plots.MUTED)
    plots._style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_title("Lap-time prediction error by model, 5-fold split by race",
                 color=plots.INK, fontsize=12, loc="left")
    plots._caption(fig1, "Error on lap time relative to the driver's race average. "
                         "41 dry races 2023–24. Source: OpenF1.")
    fig1.tight_layout(rect=(0, 0.06, 1, 1))

    # Degradation curves from the boosted model, linear slopes as dashed reference
    fig2, ax = plt.subplots(figsize=(9, 4.6))
    for comp in COMPOUNDS:
        c = curves[curves["Compound"] == comp]
        col = plots.color_for(comp)
        ax.plot(c["TyreLife"], c["Delta"], color=col, linewidth=2)
        rate = linear.wear_rates()[comp]
        ax.plot(c["TyreLife"], rate * (c["TyreLife"] - 1), color=col, linewidth=1,
                linestyle=(0, (3, 3)))
        ax.text(c["TyreLife"].iloc[-1] + 0.5, c["Delta"].iloc[-1],
                f"{comp.title()} ({rate:+.3f} s/lap linear)", color=plots.INK,
                fontsize=9, va="center")
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xlim(1, curves["TyreLife"].max() + 11)
    ax.set_xlabel("Tyre age (laps)", color=plots.MUTED)
    ax.set_ylabel("Lap time lost vs a new tyre (s)", color=plots.MUTED)
    plots._style(ax)
    ax.set_title("Predicted tyre degradation by compound, fuel held constant",
                 color=plots.INK, fontsize=12, loc="left")
    plots._caption(fig2, "Solid = boosted model averaged over 41 races; dashed = linear model. "
                         "Fuel load fixed at half-tank. Source: OpenF1.")
    fig2.tight_layout(rect=(0, 0.04, 1, 1))
    return fig1, fig2


# ------------------------------------------------------------------------ main

def main() -> None:
    from src import plots

    df = pd.read_parquet(DATA_DIR / "features.parquet")
    print(f"{len(df):,} laps from {df[GROUP].nunique()} races\n")

    cv = evaluate(df, race_splits(df))
    print("5-fold cross-validation, split by race (mean over folds):")
    print(summarise(cv).round(3).to_string())

    season = evaluate(df, season_split(df))
    print("\nTrain on 2023, test on 2024:")
    print(summarise(season).round(3).to_string())

    print("\nBoosted model error by compound (out-of-fold):")
    print(mae_by_compound(df, race_splits(df)).round(3).to_string())

    # Final models on all data
    linear = LinearFE().fit(df)
    boosted = BoostedFE().fit(df)
    print("\nLinear model coefficients (all data):")
    print(linear.coef_.round(4).to_string())
    circuit = boosted.linear.circuit_extra_wear()
    print("\nExtra wear per circuit vs average (s per lap of tyre age), top and bottom 4:")
    print(pd.concat([circuit.head(4), circuit.tail(4)]).round(3).to_string())

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(boosted, MODEL_DIR / "lap_model.joblib")
    metrics = {
        "cv_by_race": summarise(cv).round(4).reset_index().to_dict("records"),
        "season_2023_to_2024": summarise(season).round(4).reset_index().to_dict("records"),
        "linear_coefficients": linear.coef_.round(5).to_dict(),
        "circuit_extra_wear": boosted.linear.circuit_extra_wear().round(5).to_dict(),
        "laps": len(df), "races": int(df[GROUP].nunique()),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    curves = degradation_curves(boosted, df)
    fig1, fig2 = plot_results(cv, curves, linear)
    plots.save_fig(fig1, "05_model_comparison.png")
    plots.save_fig(fig2, "06_predicted_degradation.png")
    print("\nPredicted time lost vs new tyre (boosted, fuel fixed):")
    table = curves.pivot(index="TyreLife", columns="Compound", values="Delta")[COMPOUNDS]
    print(table.loc[table.index.isin([5, 10, 15, 20, 25, 30, 35])].round(2).to_string())
    print(f"\nSaved -> models/lap_model.joblib, models/metrics.json, "
          f"figures/05_model_comparison.png, figures/06_predicted_degradation.png")


if __name__ == "__main__":
    main()
