"""Step 1: load F1 race laps from the OpenF1 API and save them as a tidy table.

Each row is one lap by one driver, with its lap time, tyre info (compound, tyre
age, stint), pit / safety-car flags and the weather at the start of the lap.
No cleaning happens here (that is Step 3) - we keep every lap plus the flags
needed to filter later.

Data source: https://openf1.org (free, no login; historical data from 2023).
Raw API responses are cached in cache/openf1/ so re-runs don't re-download.

Usage:
    python -m src.data --year 2024 --gp Bahrain
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache" / "openf1"
DATA_DIR = ROOT / "data"
API = "https://api.openf1.org/v1"


# --------------------------------------------------------------------------- API

def get(endpoint: str, **params) -> list[dict]:
    """GET an OpenF1 endpoint, with a file cache and simple retry on rate limits."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = endpoint + "_" + "_".join(f"{k}={v}" for k, v in sorted(params.items()))
    cache_file = CACHE_DIR / f"{key.replace('/', '-')}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    for attempt in range(5):
        resp = requests.get(f"{API}/{endpoint}", params=params, timeout=60)
        if resp.status_code == 429:          # rate limited: back off and retry
            time.sleep(2 * (attempt + 1))
            continue
        if resp.status_code == 404:          # OpenF1 uses 404 for "no results"
            data = []
            break
        resp.raise_for_status()
        data = resp.json()
        break
    else:
        raise RuntimeError(f"OpenF1 kept rate-limiting {endpoint} {params}")

    if isinstance(data, dict):               # e.g. {"detail": "No results found."}
        data = []
    cache_file.write_text(json.dumps(data))
    time.sleep(0.4)                          # stay well under the free rate limit
    return data


def find_race(year: int, gp: str) -> dict:
    """Find the race session matching a GP name (country, city or circuit)."""
    races = get("sessions", year=year, session_name="Race")
    gp_l = gp.lower()
    matches = [
        s for s in races
        if gp_l in s["country_name"].lower()
        or gp_l in s["location"].lower()
        or gp_l in s["circuit_short_name"].lower()
    ]
    if len(matches) != 1:
        options = sorted({f"{s['location']} ({s['country_name']})" for s in races})
        raise ValueError(
            f"'{gp}' matched {len(matches)} races in {year}. "
            f"Use a city/circuit name instead. Options: {options}"
        )
    return matches[0]


# ------------------------------------------------------------------ build table

def neutralised_laps(race_control: list[dict]) -> set[int]:
    """Lap numbers run under Safety Car, Virtual Safety Car or red flag."""
    laps, start = set(), None
    for msg in sorted(race_control, key=lambda m: m["date"]):
        text = (msg.get("message") or "").upper()
        lap = msg.get("lap_number")
        if lap is None:
            continue
        if "SAFETY CAR DEPLOYED" in text or msg.get("flag") == "RED":
            start = lap if start is None else start
        elif start is not None and (
            "IN THIS LAP" in text or "ENDING" in text or "RESUME" in text
            or msg.get("flag") == "GREEN"
        ):
            laps.update(range(start, lap + 1))
            start = None
    return laps


def load_race_laps(year: int, gp: str) -> pd.DataFrame:
    """Return one row per lap for a race, with tyres, flags and weather attached."""
    race = find_race(year, gp)
    sk = race["session_key"]
    meeting = get("meetings", meeting_key=race["meeting_key"])[0]

    laps = pd.DataFrame(get("laps", session_key=sk))
    stints = pd.DataFrame(get("stints", session_key=sk))
    drivers = pd.DataFrame(get("drivers", session_key=sk))
    pits = pd.DataFrame(get("pit", session_key=sk))
    weather = pd.DataFrame(get("weather", session_key=sk))
    sc_laps = neutralised_laps(get("race_control", session_key=sk))

    # Driver code + team
    df = laps.merge(
        drivers[["driver_number", "name_acronym", "team_name"]],
        on="driver_number", how="left",
    )

    # Tyres: attach the stint each lap belongs to, then compute tyre age.
    stints = stints.dropna(subset=["lap_start", "lap_end"])
    df = df.merge(
        stints[["driver_number", "stint_number", "lap_start", "lap_end",
                "compound", "tyre_age_at_start"]],
        on="driver_number", how="left",
    )
    df = df[(df["lap_number"] >= df["lap_start"]) & (df["lap_number"] <= df["lap_end"])]
    # Laps on this set of tyres once this lap is complete (1 = first lap on them, if new).
    df["TyreLife"] = df["tyre_age_at_start"] + (df["lap_number"] - df["lap_start"]) + 1

    # Pit + safety car flags
    pit_in = set(zip(pits["driver_number"], pits["lap_number"])) if len(pits) else set()
    df["IsPitInLap"] = [(d, l) in pit_in for d, l in zip(df["driver_number"], df["lap_number"])]
    df["IsPitOutLap"] = df["is_pit_out_lap"].fillna(False).astype(bool)
    df["IsNeutralised"] = df["lap_number"].isin(sc_laps)

    # Weather: latest reading at or before the start of each lap.
    df["date_start"] = pd.to_datetime(df["date_start"], format="ISO8601")
    weather["date"] = pd.to_datetime(weather["date"], format="ISO8601")
    df = df.sort_values("date_start")
    no_start = df["date_start"].isna()       # e.g. lap 1 for some drivers
    df = pd.concat([
        pd.merge_asof(
            df[~no_start], weather.sort_values("date"),
            left_on="date_start", right_on="date", direction="backward",
        ),
        df[no_start],
    ])

    out = pd.DataFrame({
        "Year": year,
        "EventName": meeting["meeting_name"],
        "Location": race["location"],
        "SessionKey": sk,
        "Driver": df["name_acronym"],
        "DriverNumber": df["driver_number"],
        "Team": df["team_name"],
        "LapNumber": df["lap_number"].astype(int),
        "LapTimeSeconds": df["lap_duration"],
        "Sector1": df["duration_sector_1"],
        "Sector2": df["duration_sector_2"],
        "Sector3": df["duration_sector_3"],
        "Stint": df["stint_number"].astype(int),
        "Compound": df["compound"],
        "TyreLife": df["TyreLife"].astype(int),
        "IsPitInLap": df["IsPitInLap"],
        "IsPitOutLap": df["IsPitOutLap"],
        "IsNeutralised": df["IsNeutralised"],
        "AirTemp": df.get("air_temperature"),
        "TrackTemp": df.get("track_temperature"),
        "Humidity": df.get("humidity"),
        "Rainfall": df.get("rainfall"),
        "WindSpeed": df.get("wind_speed"),
    })
    out["TotalLaps"] = int(out["LapNumber"].max())
    return out.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def save(df: pd.DataFrame, year: int, gp: str) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{year}_{gp.lower().replace(' ', '_')}_R.parquet"
    df.to_parquet(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download race laps from OpenF1.")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--gp", default="Bahrain",
                        help="Country, city or circuit, e.g. 'Bahrain', 'Monza', 'Miami'")
    args = parser.parse_args()

    df = load_race_laps(args.year, args.gp)
    path = save(df, args.year, args.gp)

    print(f"Saved {len(df)} laps from {df['Driver'].nunique()} drivers "
          f"({df['EventName'].iloc[0]}, {df['TotalLaps'].iloc[0]} laps) -> {path.relative_to(ROOT)}")
    print("\nLaps per compound:")
    print(df["Compound"].value_counts().to_string())
    print(f"\nPit-in laps: {df['IsPitInLap'].sum()}   Pit-out laps: {df['IsPitOutLap'].sum()}   "
          f"SC/VSC laps: {df['IsNeutralised'].sum()}   Missing lap times: {df['LapTimeSeconds'].isna().sum()}")
    print(f"Track temp range: {df['TrackTemp'].min()}-{df['TrackTemp'].max()} °C")
    print("\nSample rows (VER, laps 15-20):")
    cols = ["Driver", "LapNumber", "LapTimeSeconds", "Compound", "TyreLife", "Stint",
            "IsPitInLap", "IsPitOutLap", "TrackTemp"]
    print(df[(df["Driver"] == "VER") & df["LapNumber"].between(15, 20)][cols].to_string(index=False))


if __name__ == "__main__":
    main()
