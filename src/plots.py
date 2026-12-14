"""Step 2: exploration plots for the lap dataset built by src/data.py.

Every function takes the laps DataFrame and returns a matplotlib Figure, so the
same code is used by the notebook, the README figures and the tests.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI needed; notebooks still display returned figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"

# Fixed colour per compound (validated for colour-blind separation + 3:1 contrast on white).
# HARD is blue rather than F1's white so it stays visible on a white background.
COMPOUND_COLORS = {
    "SOFT": "#C8102E",
    "MEDIUM": "#A88400",
    "HARD": "#3A7CC8",
    "INTERMEDIATE": "#2E9E44",
    "WET": "#7A4CC2",
}
UNKNOWN_COLOR = "#9A9A9A"
DRY = ["SOFT", "MEDIUM", "HARD"]
INK, MUTED, GRID = "#222222", "#666666", "#E6E6E6"


def _style(ax: plt.Axes) -> None:
    """Recessive axes: light grid, no top/right spines."""
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#BBBBBB")
    ax.tick_params(colors=MUTED, labelsize=9)


def _caption(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, 0.005, text, fontsize=8, color=MUTED, ha="left", va="bottom")


def color_for(compound) -> str:
    return COMPOUND_COLORS.get(compound, UNKNOWN_COLOR)


def race_label(df: pd.DataFrame) -> str:
    return f"{df['Year'].iloc[0]} {df['EventName'].iloc[0]}"


# --------------------------------------------------------------------- filters

def representative_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Light filter for exploration (Step 3 does the full cleaning).

    Keeps green-flag laps that aren't lap 1, pit-in or pit-out laps, have a lap
    time, and are within 107% of that race's fastest lap.
    """
    keep = (
        df["LapTimeSeconds"].notna()
        & (df["LapNumber"] > 1)
        & ~df["IsPitInLap"]
        & ~df["IsPitOutLap"]
        & ~df["IsNeutralised"]
    )
    out = df[keep]
    fastest = out.groupby("SessionKey")["LapTimeSeconds"].transform("min")
    return out[out["LapTimeSeconds"] <= 1.07 * fastest]


def dry_races(df: pd.DataFrame) -> pd.DataFrame:
    """Only races where every lap was on a slick (dry) compound."""
    wet = df[df["Compound"].isin(["INTERMEDIATE", "WET"])]["SessionKey"].unique()
    return df[~df["SessionKey"].isin(wet)]


# -------------------------------------------------------------- 1. strategies

def finishing_order(race: pd.DataFrame) -> list[str]:
    """Approximate classification: most laps completed, then least total time.

    A missing lap time is filled with the median time on that lap, otherwise a
    driver with a missing lap would look ~100 s faster than they were (median,
    not slowest: on a red-flag lap the slowest "lap" lasts 40 minutes).
    """
    typical = race.groupby("LapNumber")["LapTimeSeconds"].transform("median")
    race = race.assign(LapTimeSeconds=race["LapTimeSeconds"].fillna(typical))
    totals = race.groupby("Driver").agg(
        laps=("LapNumber", "max"), time=("LapTimeSeconds", "sum")
    )
    return totals.sort_values(["laps", "time"], ascending=[False, True]).index.tolist()


def stint_table(race: pd.DataFrame) -> pd.DataFrame:
    """One row per driver stint: compound, first lap, last lap, laps."""
    stints = (
        race.dropna(subset=["Stint"])
        .groupby(["Driver", "Stint"])
        .agg(Compound=("Compound", "first"),
             FirstLap=("LapNumber", "min"), LastLap=("LapNumber", "max"))
        .reset_index()
    )
    stints["Laps"] = stints["LastLap"] - stints["FirstLap"] + 1
    return stints


def plot_tyre_strategy(race: pd.DataFrame) -> plt.Figure:
    """Horizontal bars of each driver's stints, coloured and lettered by compound."""
    order = finishing_order(race)
    stints = stint_table(race)
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(order) + 1.4))

    for y, driver in enumerate(order):
        for _, s in stints[stints["Driver"] == driver].iterrows():
            ax.barh(y, s["Laps"], left=s["FirstLap"] - 1, height=0.72,
                    color=color_for(s["Compound"]), edgecolor="white", linewidth=2)
            if s["Laps"] >= 4 and isinstance(s["Compound"], str):
                ax.text(s["FirstLap"] - 1 + s["Laps"] / 2, y, s["Compound"][0],
                        ha="center", va="center", fontsize=8, color="white",
                        fontweight="bold")

    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0, race["LapNumber"].max())
    ax.set_xlabel("Lap", color=MUTED)
    _style(ax)
    ax.grid(axis="y", visible=False)
    used = [c for c in COMPOUND_COLORS if c in set(stints["Compound"])]
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color_for(c)) for c in used],
              labels=[c.title() for c in used], ncol=len(used), frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    ax.set_title(f"Tyre strategy by driver, {race_label(race)}", color=INK,
                 fontsize=12, loc="left", pad=26)
    _caption(fig, "Drivers ordered by laps completed, then total time. Source: OpenF1.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# ------------------------------------------------------------- 2. lap times

def plot_lap_times(race: pd.DataFrame, drivers: list[str]) -> plt.Figure:
    """Small multiples: lap time vs lap for each driver, dots coloured by compound."""
    laps = representative_laps(race)
    fig, axes = plt.subplots(1, len(drivers), figsize=(4 * len(drivers), 3.6),
                             sharey=True, squeeze=False)
    for ax, driver in zip(axes[0], drivers):
        d = laps[laps["Driver"] == driver]
        ax.plot(d["LapNumber"], d["LapTimeSeconds"], color="#CCCCCC", linewidth=1, zorder=1)
        for comp, g in d.groupby("Compound"):
            ax.scatter(g["LapNumber"], g["LapTimeSeconds"], s=16, color=color_for(comp),
                       edgecolor="white", linewidth=0.8, label=comp.title(), zorder=2)
        ax.set_title(driver, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Lap", color=MUTED)
        _style(ax)
    axes[0][0].set_ylabel("Lap time (s)", color=MUTED)

    seen = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(seen.values(), seen.keys(), ncol=len(seen), frameon=False,
               loc="upper right", fontsize=9)
    fig.suptitle(f"Lap times by lap, {race_label(race)}", x=0.01, ha="left",
                 color=INK, fontsize=12)
    _caption(fig, "Green-flag laps only; pit, safety-car and lap-1 laps removed. Source: OpenF1.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    return fig


# ---------------------------------------------------------- 3. degradation

def degradation_table(df: pd.DataFrame, max_age: int = 35, min_laps: int = 50) -> pd.DataFrame:
    """Median lap-time delta by compound and tyre age, across dry races.

    Delta = lap time minus that driver's median lap time in that race, so car and
    track pace cancel out. Not fuel-corrected.
    """
    laps = representative_laps(dry_races(df))
    laps = laps[laps["Compound"].isin(DRY)].copy()
    laps["Delta"] = laps["LapTimeSeconds"] - laps.groupby(
        ["SessionKey", "Driver"])["LapTimeSeconds"].transform("median")
    table = (
        laps[laps["TyreLife"] <= max_age]
        .groupby(["Compound", "TyreLife"])["Delta"]
        .agg(median="median", q25=lambda s: s.quantile(0.25),
             q75=lambda s: s.quantile(0.75), n="size")
        .reset_index()
    )
    return table[table["n"] >= min_laps]


def plot_degradation(df: pd.DataFrame) -> plt.Figure:
    table = degradation_table(df)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for comp in DRY:
        t = table[table["Compound"] == comp]
        if t.empty:
            continue
        ax.fill_between(t["TyreLife"], t["q25"], t["q75"], color=color_for(comp), alpha=0.12,
                        linewidth=0)
        ax.plot(t["TyreLife"], t["median"], color=color_for(comp), linewidth=2, label=comp.title())
        last = t.iloc[-1]
        ax.text(last["TyreLife"] + 0.5, last["median"], comp.title(), color=INK,
                fontsize=9, va="center")
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xlabel("Tyre age (laps)", color=MUTED)
    ax.set_ylabel("Lap time vs driver's race median (s)", color=MUTED)
    _style(ax)  # lines are named at their ends, so no legend
    n_races = dry_races(df)["SessionKey"].nunique()
    ax.set_title(f"Median lap-time delta by tyre age, {n_races} dry races 2023–24",
                 color=INK, fontsize=12, loc="left")
    _caption(fig, "Line = median, band = middle 50% of laps; ages with < 50 laps hidden. "
                  "Not fuel-corrected: cars also get lighter as tyres age. Source: OpenF1.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


# --------------------------------------------------------- 4. stint slopes

def stint_slopes(df: pd.DataFrame, min_laps: int = 8) -> pd.DataFrame:
    """Per stint: slope of lap time vs tyre age (s/lap), from a straight-line fit."""
    laps = representative_laps(dry_races(df))
    laps = laps[laps["Compound"].isin(DRY)]
    rows = []
    for (sk, driver, stint), g in laps.groupby(["SessionKey", "Driver", "Stint"]):
        if len(g) < min_laps:
            continue
        slope = np.polyfit(g["TyreLife"].astype(float), g["LapTimeSeconds"], 1)[0]
        rows.append({"SessionKey": sk, "Location": g["Location"].iloc[0],
                     "Driver": driver, "Stint": stint, "Compound": g["Compound"].iloc[0],
                     "Laps": len(g), "Slope": slope})
    return pd.DataFrame(rows)


def plot_stint_slopes(df: pd.DataFrame) -> plt.Figure:
    slopes = stint_slopes(df)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    data = [slopes.loc[slopes["Compound"] == c, "Slope"] for c in DRY]
    box = ax.boxplot(data, orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
                     medianprops={"color": INK, "linewidth": 2})
    for patch, comp in zip(box["boxes"], DRY):
        patch.set(facecolor=color_for(comp), alpha=0.35, edgecolor=color_for(comp))
    for i, (comp, d) in enumerate(zip(DRY, data), start=1):
        ax.text(ax.get_xlim()[1], i, f"  median {d.median():+.3f} s/lap · {len(d)} stints",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(range(1, len(DRY) + 1), [c.title() for c in DRY])
    ax.axvline(0, color="#999999", linewidth=1)
    ax.set_xlabel("Lap-time change per lap of tyre age (s/lap)", color=MUTED)
    _style(ax)
    ax.set_title("Lap-time trend within a stint, by compound", color=INK, fontsize=12, loc="left")
    _caption(fig, "One straight-line fit per stint (≥ 8 green-flag laps, dry races). Box = middle 50%, "
                  "whiskers = 1.5×IQR. Includes fuel burn-off. Source: OpenF1.")
    fig.tight_layout(rect=(0, 0.05, 0.78, 1))
    return fig


def save_fig(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return path
