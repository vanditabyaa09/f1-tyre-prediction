"""Export everything the website needs as static JSON (web/public/data/).

The site runs the strategy search in the browser, so for each race we export
the model's predicted lap-time table and let JavaScript do the rest.

    races/index.json      one entry per race: name, laps, pit loss, winner, best plans
    races/<slug>.json     lap-time table + real strategies + best plans for one race
    model.json            accuracy, wear rates, circuit wear, degradation curves
    backtest.json         2024 backtest (model's choice vs the real winner)

The lap-time table
    cost[compound][lap - 1][age - 1] = predicted lap time (s, relative units) on
    that compound, on that race lap, with tyres that old. Only ages up to the lap
    number exist, so each row is one longer than the last. Only differences
    between plans matter; the absolute level is the driver's base pace, which
    cancels out.
    The model for each race is trained WITHOUT that race, as in src/strategy.py.

Usage:
    python -m src.export_web          # all 41 dry races, ~2 minutes
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import strategy as S
from src.features import COMPOUNDS, GROUP
from src.model import BoostedFE, degradation_curves

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "web" / "public" / "data"
DECIMALS = 4          # 0.1 ms: rounding moves a 57-lap total by < 3 ms
SCHEMA_VERSION = 1


def slug_for(year: int, location: str) -> str:
    clean = "".join(ch if ch.isalnum() else "-" for ch in location.lower())
    clean = "-".join(part for part in clean.split("-") if part)
    return f"{year}-{clean}"


def plan_json(plan) -> list[list]:
    return [[comp, int(laps)] for comp, laps in plan]


def cost_json(cost: np.ndarray, total_laps: int) -> dict[str, list[list[float]]]:
    """Triangular table: for each compound, row = lap, entries = tyre ages 1..lap."""
    out = {}
    for ci, comp in enumerate(COMPOUNDS):
        rows = []
        for lap in range(1, total_laps + 1):
            vals = cost[ci, 1:lap + 1, lap]
            rows.append([round(float(v), DECIMALS) for v in vals])
        out[comp] = rows
    return out


def best_json(plans: pd.DataFrame, stops: int) -> dict | None:
    sub = plans[plans["Stops"] == stops]
    if sub.empty:
        return None
    row = sub.iloc[0]
    return {"plan": plan_json(row["Plan"]), "time": round(float(row["Time"]), 3),
            "gap": round(float(row["GapToBest"]), 3)}


def race_json(r: dict, year: int, sc_laps: int) -> dict:
    plans = r["plans"]
    actual = [{"pos": int(a["Pos"]), "driver": a["Driver"], "stops": int(a["Stops"]),
               "plan": plan_json(a["Plan"]), "finished": bool(a["Finished"]),
               "comparable": bool(a["Comparable"])}
              for _, a in r["actual"].iterrows()]
    return {
        "schema": SCHEMA_VERSION,
        "slug": slug_for(year, r["location"]),
        "year": year,
        "location": r["location"],
        "event": r["event"],
        "sessionKey": int(r["session_key"]),
        "totalLaps": int(r["total_laps"]),
        "pitLoss": round(float(r["pit_loss"]), DECIMALS),
        "pitLossSource": r["pit_source"],
        "trackTemp": round(r["track_temp"], 1),
        "scLaps": int(sc_laps),
        "compounds": COMPOUNDS,
        "minStint": S.MIN_STINT,
        "maxStint": {k: int(v) for k, v in r["max_stint"].items()},
        "plansSearched": int(len(plans)),
        "best": {"oneStop": best_json(plans, 1), "twoStop": best_json(plans, 2)},
        "top": [{"plan": plan_json(p["Plan"]), "gap": round(float(p["GapToBest"]), 3)}
                for _, p in plans.head(10).iterrows()],
        "winner": (None if r["winner"] is None else
                   {"driver": r["winner"]["Driver"], "plan": plan_json(r["winner"]["Plan"]),
                    "gap": round(float(r["winner"]["GapToBest"]), 3)}),
        "actual": actual,
        "cost": cost_json(r["cost"], int(r["total_laps"])),
    }


def index_entry(race: dict) -> dict:
    keep = ["slug", "year", "location", "event", "totalLaps", "pitLoss", "trackTemp",
            "scLaps", "plansSearched", "best", "winner"]
    entry = {k: race[k] for k in keep}
    entry["winnerActual"] = race["actual"][0] if race["actual"] else None
    return entry


def model_json(feats: pd.DataFrame) -> dict:
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    model = BoostedFE().fit(feats)
    curves = degradation_curves(model, feats)
    by_circuit = {}
    for loc, g in feats.groupby("Location"):
        c = degradation_curves(model, g)
        by_circuit[loc] = {comp: [round(float(v), 3) for v in c.loc[c["Compound"] == comp, "Delta"]]
                           for comp in COMPOUNDS}
    return {
        "schema": SCHEMA_VERSION,
        "laps": metrics["laps"],
        "races": metrics["races"],
        "cvByRace": metrics["cv_by_race"],
        "season2023to2024": metrics["season_2023_to_2024"],
        "linear": metrics["linear_coefficients"],
        "circuitExtraWear": metrics["circuit_extra_wear"],
        "curves": {comp: [round(float(v), 3) for v in curves.loc[curves["Compound"] == comp, "Delta"]]
                   for comp in COMPOUNDS},
        "curvesByCircuit": by_circuit,
    }


def write(path: Path, obj) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    path.write_text(text)
    return len(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export JSON for the website.")
    parser.add_argument("--only", help="Export a single race slug, e.g. 2024-sakhir")
    args = parser.parse_args()

    feats = pd.read_parquet(DATA_DIR / "features.parquet")
    raw = pd.read_parquet(DATA_DIR / "all_laps.parquet")
    races = feats.drop_duplicates(GROUP).sort_values(["Year", "RaceDate"])[["Year", "Location", GROUP]]

    index, total_bytes = [], 0
    for _, row in races.iterrows():
        year, loc, sk = int(row["Year"]), row["Location"], int(row[GROUP])
        slug = slug_for(year, loc)
        if args.only and slug != args.only:
            continue
        r = S.simulate(year, loc, make_figures=False)
        sc_laps = int(raw.loc[raw[GROUP] == sk].groupby("LapNumber")["IsNeutralised"].any().sum())
        race = race_json(r, year, sc_laps)
        size = write(OUT_DIR / "races" / f"{slug}.json", race)
        total_bytes += size
        index.append(index_entry(race))
        print(f"  ✓ {slug:28} {race['plansSearched']:6,} plans  {size / 1024:5.1f} KB")

    if args.only:
        return
    write(OUT_DIR / "races" / "index.json", {"schema": SCHEMA_VERSION, "races": index})
    total_bytes += write(OUT_DIR / "model.json", model_json(feats))
    bt = pd.read_csv(ROOT / "models" / "strategy_backtest_2024.csv")
    bt = bt.replace([np.inf], None).astype(object).where(bt.notna(), None)
    total_bytes += write(OUT_DIR / "backtest.json",
                         {"schema": SCHEMA_VERSION, "year": 2024, "rows": bt.to_dict("records")})
    print(f"\n{len(index)} races exported, {total_bytes / 1024:.0f} KB total -> {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
