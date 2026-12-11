"""Step 3: clean the lap dataset so it only holds representative racing laps.

Rules run in order, and each one reports how many laps it removed, so the
cleaning is easy to explain (and to check in the README):

  1. missing_lap_time   no lap time recorded
  2. wet_race           race used Intermediate/Wet tyres (model is dry-only)
  3. non_dry_compound   compound unknown / not Soft, Medium or Hard
  4. lap_one            standing start, not a flying lap
  5. pit_in_lap         slows down to enter the pit lane
  6. pit_out_lap        leaves the pit lane (includes red-flag restarts)
  7. neutralised        Safety Car, Virtual Safety Car or red flag
  8. sc_restart_lap     first lap after a neutralised period (cold tyres, bunched up)
  9. missing_track_temp no weather reading for the lap
 10. slow_vs_race       slower than 105% of the race's median clean lap (damage,
                        yellow flags, being lapped). Median, not fastest lap: the
                        fastest lap is a late fresh-tyre push, and 107% of it would
                        throw away normal heavy-fuel laps the model needs.
 11. stint_outlier      far slower than the driver's neighbouring laps in that stint
                        (traffic, a mistake, a damaged car)

Usage:
    python -m src.clean          # data/all_laps.parquet -> data/clean_laps.parquet
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DRY = {"SOFT", "MEDIUM", "HARD"}

# A lap is a stint outlier when it is this much slower than its neighbours' median:
# at least OUTLIER_MIN_S seconds AND at least OUTLIER_MADS robust standard deviations.
OUTLIER_MIN_S = 1.0
OUTLIER_MADS = 3.0
MIN_STINT_LAPS_FOR_FIT = 5
ROLLING_WINDOW = 5


def wet_session_keys(df: pd.DataFrame) -> set:
    return set(df.loc[df["Compound"].isin(["INTERMEDIATE", "WET"]), "SessionKey"])


def restart_laps(df: pd.DataFrame) -> pd.Series:
    """True for the first lap after each run of neutralised laps in a race."""
    sc = (df.groupby(["SessionKey", "LapNumber"])["IsNeutralised"].any()
          .rename("sc").reset_index().sort_values(["SessionKey", "LapNumber"]))
    sc["restart"] = ~sc["sc"] & sc.groupby("SessionKey")["sc"].shift(1, fill_value=False)
    restarts = set(zip(sc.loc[sc["restart"], "SessionKey"], sc.loc[sc["restart"], "LapNumber"]))
    return pd.Series([(s, n) in restarts for s, n in zip(df["SessionKey"], df["LapNumber"])],
                     index=df.index)


def slow_vs_race(df: pd.DataFrame, limit: float = 1.05) -> pd.Series:
    median = df.groupby("SessionKey")["LapTimeSeconds"].transform("median")
    return df["LapTimeSeconds"] > limit * median


def stint_outliers(df: pd.DataFrame) -> pd.Series:
    """Laps much slower than the laps around them in the same stint.

    Each lap is compared with the rolling median of its neighbours (a 5-lap
    window). A local median follows gradual tyre wear, a tyre "cliff" and pace
    steps, so only one-off spikes are flagged. Only slow laps are removed: a lap
    far *faster* than its neighbours (e.g. a fastest-lap attempt) is real pace.
    """
    flags = pd.Series(False, index=df.index)
    for _, g in df.groupby(["SessionKey", "Driver", "Stint"]):
        if len(g) < MIN_STINT_LAPS_FOR_FIT:
            continue
        times = g.sort_values("LapNumber")["LapTimeSeconds"]
        local = times.rolling(ROLLING_WINDOW, center=True, min_periods=3).median()
        resid = times - local
        mad = (resid - resid.median()).abs().median() * 1.4826   # robust std
        threshold = max(OUTLIER_MIN_S, OUTLIER_MADS * mad)
        flags.loc[times.index] = resid > threshold
    return flags


def clean_laps(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the rules in order. Returns (clean laps, report of laps removed per rule)."""
    wet = wet_session_keys(df)
    rules = [
        ("missing_lap_time", lambda d: d["LapTimeSeconds"].isna()),
        ("wet_race", lambda d: d["SessionKey"].isin(wet)),
        ("non_dry_compound", lambda d: ~d["Compound"].isin(DRY)),
        ("lap_one", lambda d: d["LapNumber"] == 1),
        ("pit_in_lap", lambda d: d["IsPitInLap"]),
        ("pit_out_lap", lambda d: d["IsPitOutLap"]),
        ("neutralised", lambda d: d["IsNeutralised"]),
        ("sc_restart_lap", restart_laps),
        ("missing_track_temp", lambda d: d["TrackTemp"].isna()),
        ("slow_vs_race", slow_vs_race),
        ("stint_outlier", stint_outliers),
    ]
    # Restart laps must be found on the full race (before neutralised laps are dropped).
    restart_flags = restart_laps(df)

    report, current = [], df
    for name, rule in rules:
        drop = restart_flags.loc[current.index] if name == "sc_restart_lap" else rule(current)
        drop = drop.fillna(False).astype(bool)
        report.append({"rule": name, "removed": int(drop.sum()), "remaining": int((~drop).sum())})
        current = current[~drop]

    report = pd.DataFrame(report)
    report["removed_pct"] = (100 * report["removed"] / len(df)).round(1)
    return current.reset_index(drop=True), report


def main() -> None:
    raw = pd.read_parquet(DATA_DIR / "all_laps.parquet")
    clean, report = clean_laps(raw)
    out = DATA_DIR / "clean_laps.parquet"
    clean.to_parquet(out, index=False)

    print(f"Raw laps: {len(raw):,}\n")
    print(report.to_string(index=False))
    print(f"\nClean laps: {len(clean):,} ({len(clean) / len(raw):.1%} kept) from "
          f"{clean['SessionKey'].nunique()} races, {clean['Driver'].nunique()} drivers")
    print("\nClean laps per compound:")
    print(clean["Compound"].value_counts().to_string())
    print(f"\nSaved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
