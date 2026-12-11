"""Step 4: turn clean laps into model features.

Target
    LapDelta = lap time - that driver's average clean lap in that race.
    This cancels car, driver and circuit speed, so the model only has to learn
    how tyres, fuel and temperature move lap time. For strategy comparison
    (Step 6) only differences between plans matter, so a per-driver offset is
    all we lose.

    Important: a driver's average depends on their own strategy (when they
    pitted, which tyres they used). Centring only the target therefore biases
    the fit - on synthetic data with a true fuel effect of 3.0 s it estimated
    3.8 s (4.3 s with the median). The fix is a *fixed-effects* fit: centre the
    features within each driver-race too (`within`). That recovers the truth.

Features
    Compound one-hot      IsSoft / IsMedium / IsHard
    TyreLife              laps on this set of tyres
    TyreLife_<compound>   tyre age x compound: a separate wear rate per compound
                          (lets a linear model fit it; tree models don't need it)
    FuelLoad              1 - LapNumber / TotalLaps: 1 = full tank, 0 = empty.
                          Lap number scaled per race, so a 44-lap Spa and a
                          78-lap Monaco are comparable.
    TrackTemp             track temperature (deg C)
    TrackTempDelta        track temp minus the race average (changes within a race)
    Circuit_<name>        one-hot circuit, so wear can differ by track

Usage:
    python -m src.features     # data/clean_laps.parquet -> data/features.parquet
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
TARGET = "LapDelta"
GROUP = "SessionKey"           # split train/test by race, never within a race
DRIVER_RACE = ["SessionKey", "Driver"]   # one fixed effect (baseline pace) per driver per race

BASE_FEATURES = (
    [f"Is{c.title()}" for c in COMPOUNDS]
    + ["TyreLife"]
    + [f"TyreLife_{c.title()}" for c in COMPOUNDS]
    + ["FuelLoad", "TrackTemp", "TrackTempDelta"]
)


def circuit_columns(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("Circuit_"))


def feature_columns(df: pd.DataFrame) -> list[str]:
    return BASE_FEATURES + circuit_columns(df)


def build_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Add target and feature columns to clean laps (one row per lap)."""
    df = clean.copy()
    unexpected = set(df["Compound"]) - set(COMPOUNDS)
    if unexpected:
        raise ValueError(f"Run src.clean first: unexpected compounds {unexpected}")

    df[TARGET] = df["LapTimeSeconds"] - df.groupby(DRIVER_RACE)[
        "LapTimeSeconds"].transform("mean")

    df["TyreLife"] = df["TyreLife"].astype(float)
    for c in COMPOUNDS:
        is_c = (df["Compound"] == c).astype(float)
        df[f"Is{c.title()}"] = is_c
        df[f"TyreLife_{c.title()}"] = df["TyreLife"] * is_c

    df["FuelLoad"] = 1.0 - df["LapNumber"] / df["TotalLaps"]
    df["TrackTempDelta"] = df["TrackTemp"] - df.groupby("SessionKey")["TrackTemp"].transform("mean")

    circuits = pd.get_dummies(df["Location"], prefix="Circuit", dtype=float)
    circuits.columns = [c.replace(" ", "_").replace("-", "_") for c in circuits.columns]
    return pd.concat([df, circuits], axis=1)


def within(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Centre columns within each driver-race (the fixed-effects transform)."""
    return df[cols] - df.groupby(DRIVER_RACE)[cols].transform("mean")


# Compound dummies sum to 1 in every row, so after centring one is redundant:
# Hard is the reference, and Soft/Medium become offsets relative to it.
FE_COLUMNS = ["IsSoft", "IsMedium"] + [f"TyreLife_{c.title()}" for c in COMPOUNDS] + ["FuelLoad"]


def separation_check(feats: pd.DataFrame, cols: list[str] = FE_COLUMNS) -> pd.Series:
    """Fixed-effects least-squares fit of lap time on fuel + per-compound wear.

    If the features separate the two effects we expect a clearly positive fuel
    coefficient (heavier car = slower) and positive wear rates, Soft > Medium > Hard.
    """
    X = within(feats, cols).to_numpy()
    y = feats[TARGET].to_numpy()          # already centred within driver-race
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return pd.Series(coef, index=cols)


def main() -> None:
    clean = pd.read_parquet(DATA_DIR / "clean_laps.parquet")
    feats = build_features(clean)
    out = DATA_DIR / "features.parquet"
    feats.to_parquet(out, index=False)

    cols = feature_columns(feats)
    print(f"{len(feats):,} laps · {len(cols)} features "
          f"({len(BASE_FEATURES)} base + {len(circuit_columns(feats))} circuits) · target {TARGET}")
    print(f"\nTarget {TARGET}: mean {feats[TARGET].mean():+.3f} s, std {feats[TARGET].std():.3f} s, "
          f"range {feats[TARGET].min():+.2f} to {feats[TARGET].max():+.2f} s")
    print("\nCorrelation with target:")
    print(feats[BASE_FEATURES + [TARGET]].corr()[TARGET].drop(TARGET).round(3).to_string())
    print(f"\nTyre age vs fuel load correlation: {feats['TyreLife'].corr(feats['FuelLoad']):+.3f} "
          "(moderate: pit timing varies, so the two can still be told apart)")
    print(f"Track temp change vs fuel load correlation: "
          f"{feats['TrackTempDelta'].corr(feats['FuelLoad']):+.3f} (tracks usually cool as the race goes on)")

    coef = separation_check(feats)
    total_laps = feats.groupby("SessionKey")["TotalLaps"].first().mean()
    print("\nSeparation check (fixed-effects linear fit):")
    print(f"  Fuel: full tank costs {coef['FuelLoad']:+.2f} s/lap "
          f"≈ {coef['FuelLoad'] / total_laps:+.3f} s per lap of fuel")
    for c in COMPOUNDS:
        print(f"  {c.title():6} wear: {coef[f'TyreLife_{c.title()}']:+.3f} s per lap of tyre age")
    print(f"\nSaved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
