"""Step 6: compare one-stop vs two-stop strategies with the lap-time model.

For a chosen race the simulator tries every legal plan:
  * one stop: 2 stints, two different dry compounds
  * two stops: 3 stints, at least two different dry compounds (F1 rule)
  * every pit lap, with each stint between MIN_STINT laps and the tyre age that
    95% of that compound's real laps fall under (no extrapolating the model)

Race time of a plan = sum of predicted lap times + stops x pit loss.

  Predicted lap time  from the boosted model (Step 5), trained on every race
                      EXCEPT the one being simulated, so its advice is honest.
  Pit loss            measured from the race itself: pit-in lap + pit-out lap
                      minus two normal laps, median over green-flag stops.

Assumptions (also in the README): every stint starts on new tyres, no safety
cars, no traffic, the driver's base pace is the same for every plan.

Usage:
    python -m src.strategy --year 2024 --gp Sakhir
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import COMPOUNDS, GROUP, build_features
from src.model import BoostedFE

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MIN_STINT = 5
MIN_STOPS_FOR_PIT_LOSS = 5


# ------------------------------------------------------------------ race facts

def find_race(feats: pd.DataFrame, year: int, gp: str) -> int:
    gp_l = gp.lower()
    races = feats[feats["Year"] == year].drop_duplicates(GROUP)
    match = races[races["Location"].str.lower().str.contains(gp_l)
                  | races["EventName"].str.lower().str.contains(gp_l)]
    if len(match) != 1:
        raise ValueError(f"'{gp}' matched {len(match)} dry races in {year}. "
                         f"Options: {sorted(races['Location'])}")
    return int(match[GROUP].iloc[0])


def pit_stop_losses(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Time lost to each green-flag stop: pit-in + pit-out lap minus two normal laps."""
    base = clean.groupby(["SessionKey", "Driver"])["LapTimeSeconds"].median().rename("Base")
    r = raw.sort_values(["SessionKey", "Driver", "LapNumber"])
    nxt = r.groupby(["SessionKey", "Driver"])[["LapNumber", "LapTimeSeconds",
                                               "IsPitOutLap", "IsNeutralised"]].shift(-1)
    is_stop = (r["IsPitInLap"]
               & nxt["IsPitOutLap"].eq(True)
               & (nxt["LapNumber"] == r["LapNumber"] + 1)
               & ~r["IsNeutralised"] & nxt["IsNeutralised"].eq(False))
    stops = r.loc[is_stop, ["SessionKey", "Location", "Driver", "LapNumber", "LapTimeSeconds"]]
    stops = stops.assign(Pair=stops["LapTimeSeconds"] + nxt.loc[is_stop, "LapTimeSeconds"])
    stops = stops.join(base, on=["SessionKey", "Driver"]).dropna(subset=["Pair", "Base"])
    stops["Loss"] = stops["Pair"] - 2 * stops["Base"]
    return stops


def pit_loss_for(stops: pd.DataFrame, session_key: int, location: str) -> tuple[float, str]:
    """Median loss for this race; fall back to the circuit, then all races."""
    for subset, source in [(stops[stops["SessionKey"] == session_key], "this race"),
                           (stops[stops["Location"] == location], "this circuit, both seasons"),
                           (stops, "all races")]:
        if len(subset) >= MIN_STOPS_FOR_PIT_LOSS:
            return float(subset["Loss"].median()), f"{source}, {len(subset)} stops"
    raise ValueError("not enough pit stops to estimate pit loss")


def max_stint_lengths(feats: pd.DataFrame, quantile: float = 0.99) -> dict[str, int]:
    """Longest stint allowed per compound: the tyre age 99% of real laps fall under.

    (95% was too strict: it made a one-stop impossible in 70+ lap races, though
    e.g. Zandvoort 2024 was won on a one-stop.)
    """
    return {c: int(feats.loc[feats["Compound"] == c, "TyreLife"].quantile(quantile))
            for c in COMPOUNDS}


# ------------------------------------------------------------- lap-cost table

def lap_cost_table(model, race: pd.DataFrame, total_laps: int) -> np.ndarray:
    """cost[c, age, lap]: predicted lap time (model units) on compound c, tyre age, race lap.

    Index 0 is unused for age and lap so they can be used as 1-based laps.
    """
    ages, laps = np.meshgrid(np.arange(1, total_laps + 1), np.arange(1, total_laps + 1),
                             indexing="ij")
    valid = ages <= laps
    ages, laps = ages[valid], laps[valid]
    template = race.iloc[0]
    rows = []
    for comp in COMPOUNDS:
        grid = pd.DataFrame({"TyreLife": ages.astype(float), "LapNumber": laps})
        grid["Compound"] = comp
        for c in COMPOUNDS:
            grid[f"Is{c.title()}"] = float(c == comp)
            grid[f"TyreLife_{c.title()}"] = grid["TyreLife"] * (c == comp)
        grid["FuelLoad"] = 1 - grid["LapNumber"] / total_laps
        grid["TrackTemp"] = race["TrackTemp"].mean()
        grid["TrackTempDelta"] = 0.0
        grid["Location"] = template["Location"]
        rows.append(grid)
    grid = pd.concat(rows, ignore_index=True)
    pred = model.predict(grid)

    cost = np.full((len(COMPOUNDS), total_laps + 1, total_laps + 1), np.nan)
    n = valid.sum()
    for i in range(len(COMPOUNDS)):
        cost[i, ages, laps] = pred[i * n:(i + 1) * n]
    return cost


def stint_cost_table(cost: np.ndarray) -> np.ndarray:
    """stint[c, start, length]: total predicted time of a stint on new tyres."""
    n_comp, size, _ = cost.shape
    total_laps = size - 1
    stint = np.full((n_comp, size, size), np.nan)
    for c in range(n_comp):
        for start in range(1, total_laps + 1):
            length = np.arange(1, total_laps - start + 2)
            stint[c, start, length] = np.cumsum(cost[c, length, start + length - 1])
    return stint


# ------------------------------------------------------------------- search

def enumerate_plans(total_laps: int, max_stint: dict[str, int], min_stint: int = MIN_STINT):
    """Yield every legal 1- and 2-stop plan as a tuple of (compound, laps) stints."""
    def ok(comp, length):
        return min_stint <= length <= max_stint[comp]

    for c1, c2 in product(COMPOUNDS, repeat=2):
        if c1 == c2:
            continue
        for l1 in range(min_stint, total_laps - min_stint + 1):
            l2 = total_laps - l1
            if ok(c1, l1) and ok(c2, l2):
                yield ((c1, l1), (c2, l2))
    for c1, c2, c3 in product(COMPOUNDS, repeat=3):
        if len({c1, c2, c3}) < 2:
            continue
        for l1 in range(min_stint, total_laps - 2 * min_stint + 1):
            for l2 in range(min_stint, total_laps - l1 - min_stint + 1):
                l3 = total_laps - l1 - l2
                if ok(c1, l1) and ok(c2, l2) and ok(c3, l3):
                    yield ((c1, l1), (c2, l2), (c3, l3))


def plan_time(plan, stint: np.ndarray, pit_loss: float) -> float:
    start, total = 1, 0.0
    for comp, length in plan:
        total += stint[COMPOUNDS.index(comp), start, length]
        start += length
    return total + (len(plan) - 1) * pit_loss


def describe(plan) -> str:
    """e.g. 'S 17 → H 20 → S 20 (pit laps 17, 37)'."""
    stints = " → ".join(f"{c[0]} {n}" for c, n in plan)
    pits = np.cumsum([n for _, n in plan])[:-1]
    return f"{stints}  (pit lap{'s' if len(pits) > 1 else ''} {', '.join(map(str, pits))})"


def search(stint: np.ndarray, total_laps: int, pit_loss: float,
           max_stint: dict[str, int]) -> pd.DataFrame:
    rows = [{"Plan": p, "Stops": len(p) - 1, "Time": plan_time(p, stint, pit_loss)}
            for p in enumerate_plans(total_laps, max_stint)]
    plans = pd.DataFrame(rows).sort_values("Time").reset_index(drop=True)
    plans["GapToBest"] = plans["Time"] - plans["Time"].min()
    plans["Strategy"] = plans["Plan"].map(describe)
    return plans


def lap_series(plan, cost: np.ndarray, pit_loss: float) -> np.ndarray:
    """Predicted time of each lap of a plan, pit loss added on each pit-in lap."""
    times, lap = [], 1
    for i, (comp, length) in enumerate(plan):
        c = COMPOUNDS.index(comp)
        times += [cost[c, age, lap + age - 1] for age in range(1, length + 1)]
        lap += length
        if i < len(plan) - 1:
            times[-1] += pit_loss
    return np.array(times)


# ------------------------------------------------------------ actual strategy

def strategy_stops(raw_race: pd.DataFrame) -> pd.Series:
    """Pit stops per driver, not counting red-flag pit-lane entries.

    Under a red flag the whole field drives into the pit lane, which OpenF1 logs
    as a pit entry. A lap on which half the field or more "pitted" AND the lap
    took over 1.5x a normal lap is treated as a red flag, not a strategy stop.
    """
    pit = raw_race[raw_race["IsPitInLap"]]
    per_lap = pit.groupby("LapNumber")["Driver"].nunique()
    lap_time = raw_race.groupby("LapNumber")["LapTimeSeconds"].median()
    # Mass pit entry AND a very long lap: red flag. (A safety car also brings
    # many cars in on the same lap, but those are real, cheap stops.)
    red_flag_laps = [lap for lap, n in per_lap.items()
                     if n >= raw_race["Driver"].nunique() / 2
                     and not lap_time.get(lap, np.nan) <= 1.5 * raw_race["LapTimeSeconds"].median()]
    # (`not <=` also catches a lap with no times at all, e.g. Monaco 2024 lap 1)
    real = pit[~pit["LapNumber"].isin(red_flag_laps)]
    return real.groupby("Driver").size().reindex(raw_race["Driver"].unique(), fill_value=0)


def classification(raw_race: pd.DataFrame, results: pd.DataFrame | None = None) -> list[str]:
    """Drivers in finishing order: the official result when we have it.

    Without official results the order is rebuilt from lap times, which can be
    wrong after a red flag (Monaco 2024) or a disqualification (Spa 2024).
    """
    from src.plots import finishing_order
    if results is not None:
        res = results[results["SessionKey"] == raw_race["SessionKey"].iloc[0]]
        if len(res):
            ordered = res.sort_values("Order")["Driver"].tolist()
            return ordered + [d for d in finishing_order(raw_race) if d not in ordered]
    return finishing_order(raw_race)


def actual_plans(raw_race: pd.DataFrame, results: pd.DataFrame | None = None) -> pd.DataFrame:
    """The plan each driver really ran, in finishing order."""
    from src.plots import stint_table
    stints = stint_table(raw_race)
    stops_by_driver = strategy_stops(raw_race)
    total = raw_race["LapNumber"].max()
    rows = []
    for pos, drv in enumerate(classification(raw_race, results), start=1):
        if drv not in stops_by_driver.index:      # classified but no laps (e.g. did not start)
            continue
        s = stints[stints["Driver"] == drv].sort_values("Stint")
        plan = tuple((c, int(n)) for c, n in zip(s["Compound"], s["Laps"]))
        # Stops = real pit-lane visits; a tyre change under a red flag is not a stop.
        stops = int(stops_by_driver[drv])
        rows.append({"Pos": pos, "Driver": drv, "Plan": plan, "Stops": stops,
                     "Finished": int(s["LastLap"].max()) == total,
                     # Comparable with simulated plans only if stints = stops + 1 and the
                     # plan is legal (>= 2 stints; a 0-stop is only possible after a red flag).
                     "Comparable": len(plan) - 1 == stops and len(plan) >= 2})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- figures

def plot_strategies(race_name, plans, cost, pit_loss, winner):
    from src import plots
    import matplotlib.pyplot as plt

    best1 = plans[plans["Stops"] == 1].iloc[0]
    best2 = plans[plans["Stops"] == 2].iloc[0]

    # 1) Race trace: each plan's gap to a constant average pace (the fastest plan's
    #    average lap). Pit stops show as drops, fresh tyres as the line climbing back.
    best_laps = lap_series(plans.iloc[0]["Plan"], cost, pit_loss)
    avg_pace = best_laps.mean()
    laps = np.arange(1, len(best_laps) + 1)
    fig1, ax = plt.subplots(figsize=(9, 4.8))
    lines = [(best1, "Best 1-stop", "#3A7CC8", "-"),
             (best2, "Best 2-stop", "#C8102E", "-")]
    if winner is not None:
        lines.append((winner, f"{winner['Driver']} actual (winner)", "#555555", (0, (3, 2))))
    for row, label, color, style in lines:
        trace = laps * avg_pace - np.cumsum(lap_series(row["Plan"], cost, pit_loss))
        gap = row["GapToBest"]
        ax.plot(laps, trace, color=color, linewidth=2, linestyle=style,
                label=f"{label}: {describe(row['Plan']).split('  ')[0]}  (+{gap:.1f} s)")
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xlim(1, len(laps))
    ax.set_xlabel("Lap", color=plots.MUTED)
    ax.set_ylabel("Ahead (+) / behind (−) average pace (s)", color=plots.MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    plots._style(ax)
    ax.set_title(f"Predicted race trace by strategy, {race_name}",
                 color=plots.INK, fontsize=12, loc="left")
    plots._caption(fig1, f"Gap to a constant pace = the fastest plan's average lap. Pit loss "
                         f"{pit_loss:.1f} s per stop. New tyres each stint, no safety car or traffic. "
                         f"Model trained without this race. Source: OpenF1.")
    fig1.tight_layout(rect=(0, 0.04, 1, 1))

    # 2) One-stop: total race time vs pit lap for each compound pair
    fig2, ax = plt.subplots(figsize=(9, 4.4))
    one = plans[plans["Stops"] == 1].copy()
    one["Pit"] = one["Plan"].map(lambda p: p[0][1])
    one["Pair"] = one["Plan"].map(lambda p: f"{p[0][0].title()} → {p[1][0].title()}")
    styles = {"SOFT": "-", "MEDIUM": (0, (4, 2)), "HARD": (0, (1, 1.5))}
    for pair, g in one.groupby("Pair"):
        g = g.sort_values("Pit")
        first = g["Plan"].iloc[0][0][0]
        second = g["Plan"].iloc[0][1][0]
        ax.plot(g["Pit"], g["GapToBest"], color=plots.color_for(second), linestyle=styles[first],
                linewidth=2)
        end = g.iloc[-1]
        ax.text(end["Pit"] + 0.4, end["GapToBest"], pair, fontsize=8.5, color=plots.INK, va="center")
    ax.axhline(best2["GapToBest"], color="#999999", linewidth=1, linestyle=(0, (3, 3)))
    ax.text(ax.get_xlim()[0] + 0.5, best2["GapToBest"], " best 2-stop", fontsize=8.5,
            color=plots.MUTED, va="bottom")
    ax.set_xlabel("Pit lap", color=plots.MUTED)
    ax.set_ylabel("Race time behind fastest plan (s)", color=plots.MUTED)
    plots._style(ax)
    ax.set_title(f"One-stop race time by pit lap, {race_name}", color=plots.INK,
                 fontsize=12, loc="left")
    plots._caption(fig2, "Line colour = second-stint compound; line style = first-stint compound "
                         "(solid Soft, dashed Medium, dotted Hard). Source: OpenF1.")
    fig2.tight_layout(rect=(0, 0.04, 0.9, 1))
    return fig1, fig2


# ---------------------------------------------------------------------- main

def simulate(year: int, gp: str, make_figures: bool = True) -> dict:
    feats = pd.read_parquet(DATA_DIR / "features.parquet")
    raw = pd.read_parquet(DATA_DIR / "all_laps.parquet")
    clean = pd.read_parquet(DATA_DIR / "clean_laps.parquet")

    sk = find_race(feats, year, gp)
    race = feats[feats[GROUP] == sk]
    raw_race = raw[raw[GROUP] == sk]
    total_laps = int(race["TotalLaps"].iloc[0])
    location = race["Location"].iloc[0]
    race_name = f"{year} {race['EventName'].iloc[0]}"

    model = BoostedFE().fit(feats[feats[GROUP] != sk])          # never trained on this race
    pit_loss, pit_source = pit_loss_for(pit_stop_losses(raw, clean), sk, location)
    max_stint = max_stint_lengths(feats)

    cost = lap_cost_table(model, race, total_laps)
    plans = search(stint_cost_table(cost), total_laps, pit_loss, max_stint)

    results_file = DATA_DIR / "results.parquet"
    results = pd.read_parquet(results_file) if results_file.exists() else None
    actual = actual_plans(raw_race, results)
    winner = actual.iloc[0]
    winner_row = None
    if winner["Finished"] and winner["Comparable"]:   # skip red-flag tyre changes
        winner_time = plan_time(winner["Plan"], stint_cost_table(cost), pit_loss)
        winner_row = {"Driver": winner["Driver"], "Plan": winner["Plan"],
                      "GapToBest": winner_time - plans["Time"].min()}

    result = {"race": race_name, "total_laps": total_laps, "pit_loss": pit_loss,
              "pit_source": pit_source, "plans": plans, "actual": actual,
              "winner": winner_row, "max_stint": max_stint,
              "cost": cost, "session_key": sk, "location": location,
              "event": race["EventName"].iloc[0], "track_temp": float(race["TrackTemp"].mean())}
    if make_figures:
        from src import plots
        slug = f"{year}_{location.lower().replace(' ', '_')}"
        f1, f2 = plot_strategies(race_name, plans, cost, pit_loss, winner_row)
        result["figures"] = [plots.save_fig(f1, f"07_strategy_trace_{slug}.png"),
                             plots.save_fig(f2, f"08_one_stop_pit_window_{slug}.png")]
    return result


def backtest(year: int = 2024) -> pd.DataFrame:
    """Run the simulator on every dry race of a season and compare with the winner."""
    feats = pd.read_parquet(DATA_DIR / "features.parquet")
    raw = pd.read_parquet(DATA_DIR / "all_laps.parquet")
    rows = []
    for loc in feats.loc[feats["Year"] == year].drop_duplicates(GROUP)["Location"]:
        r = simulate(year, loc, make_figures=False)
        plans = r["plans"]
        b1 = plans.loc[plans["Stops"] == 1, "Time"].min()
        b2 = plans.loc[plans["Stops"] == 2, "Time"].min()
        win = r["actual"].iloc[0]
        sk = find_race(feats, year, loc)
        sc_laps = int(raw.loc[raw[GROUP] == sk].groupby("LapNumber")["IsNeutralised"].any().sum())
        rows.append({
            "Race": loc, "Laps": r["total_laps"], "PitLoss": round(r["pit_loss"], 1),
            "Model": "1-stop" if b1 <= b2 else "2-stop",
            "Margin": round(abs(b1 - b2), 1),
            "Winner": f"{win['Driver']} {win['Stops']}-stop",
            "WinnerGap": round(r["winner"]["GapToBest"], 1) if r["winner"] else np.nan,
            "SCLaps": sc_laps,
        })
    out = pd.DataFrame(rows)
    out["Agree"] = out["Model"].str[0] == out["Winner"].str.split().str[1].str[0]
    out["Margin"] = out["Margin"].where(out["Margin"].notna(), np.inf)   # no legal 1-stop
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare 1-stop vs 2-stop strategies.")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--gp", default="Sakhir", help="Circuit or event, e.g. Sakhir, Monza")
    parser.add_argument("--backtest", action="store_true",
                        help="Run every dry race of --year and compare with the winners")
    args = parser.parse_args()

    if args.backtest:
        bt = backtest(args.year)
        print(bt.to_string(index=False))
        clean_races = bt[bt["SCLaps"] == 0]
        print(f"\nModel's stop count matches the winner's: {bt['Agree'].sum()}/{len(bt)} races "
              f"({clean_races['Agree'].sum()}/{len(clean_races)} races without a safety car)")
        print(f"Winner's actual plan vs model's best: median +{bt['WinnerGap'].median():.1f} s")
        bt.to_csv(ROOT / "models" / f"strategy_backtest_{args.year}.csv", index=False)
        return

    r = simulate(args.year, args.gp)
    plans = r["plans"]
    print(f"{r['race']} · {r['total_laps']} laps · pit loss {r['pit_loss']:.1f} s "
          f"({r['pit_source']}) · {len(plans):,} plans tried")
    print(f"Max stint length (99% of real laps): {r['max_stint']}\n")
    for stops in (1, 2):
        print(f"Top 3 {stops}-stop plans:")
        for _, p in plans[plans["Stops"] == stops].head(3).iterrows():
            print(f"  {p['Strategy']:42} +{p['GapToBest']:5.1f} s")
    b1 = plans[plans["Stops"] == 1].iloc[0]["Time"]
    b2 = plans[plans["Stops"] == 2].iloc[0]["Time"]
    faster = "2-stop" if b2 < b1 else "1-stop"
    print(f"\nVerdict: best {faster} is faster by {abs(b1 - b2):.1f} s over the race.")

    print("\nWhat the top 5 actually ran:")
    for _, a in r["actual"].head(5).iterrows():
        note = "" if a["Comparable"] else f"  ({a['Stops']} pit stops; other tyre changes under red flag)"
        print(f"  P{a['Pos']} {a['Driver']}: {describe(a['Plan'])}{note}")
    if r["winner"]:
        print(f"\nWinner's actual plan, under the model: +{r['winner']['GapToBest']:.1f} s "
              "behind the model's fastest plan")
    for f in r.get("figures", []):
        print(f"Saved -> {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
