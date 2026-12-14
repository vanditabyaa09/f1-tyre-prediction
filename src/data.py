"""Step 1: load F1 race laps from the OpenF1 API and save them as a tidy table.

Each row is one lap by one driver, with its lap time, tyre info (compound, tyre
age, stint), pit / safety-car flags and the weather at the start of the lap.
No cleaning happens here (that is Step 3) - we keep every lap plus the flags
needed to filter later.

Data source: https://openf1.org (free, no login; historical data from 2023).
Raw API responses are cached in cache/openf1/ so re-runs don't re-download.

Usage:
    python -m src.data --seasons 2023 2024      # every race -> data/all_laps.parquet
    python -m src.data --year 2024 --gp Bahrain   # one race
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


def list_races(year: int) -> list[dict]:
    """All Grand Prix race sessions of a season that have already finished (no sprints)."""
    now = pd.Timestamp.now(tz="UTC")
    races = get("sessions", year=year, session_name="Race")
    return sorted(
        (r for r in races
         if not r.get("is_cancelled") and pd.Timestamp(r["date_end"]) < now),
        key=lambda r: r["date_start"],
    )


def load_race_laps(year: int, gp: str) -> pd.DataFrame:
    """Return one row per lap for a race, found by name (e.g. 'Bahrain')."""
    return load_session_laps(find_race(year, gp))


def load_session_laps(race: dict) -> pd.DataFrame:
    """Return one row per lap for a race session, with tyres, flags and weather attached."""
    year = race["year"]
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
    df = df.sort_values("date_start")
    if len(weather):
        weather["date"] = pd.to_datetime(weather["date"], format="ISO8601")
        no_start = df["date_start"].isna()   # e.g. lap 1 for some drivers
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
        "RaceDate": race["date_start"][:10],
        "SessionKey": sk,
        "Driver": df["name_acronym"],
        "DriverNumber": df["driver_number"],
        "Team": df["team_name"],
        "LapNumber": df["lap_number"].astype(int),
        "LapTimeSeconds": df["lap_duration"],
        "Sector1": df["duration_sector_1"],
        "Sector2": df["duration_sector_2"],
        "Sector3": df["duration_sector_3"],
        "Stint": df["stint_number"].astype("Int64"),
        "Compound": df["compound"],
        "TyreLife": df["TyreLife"].astype("Int64"),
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


def save(df: pd.DataFrame, name: str) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def race_file_name(race: dict) -> str:
    return f"races/{race['year']}_{race['date_start'][5:10]}_{race['location'].lower().replace(' ', '_')}.parquet"


def load_session_results(race: dict) -> pd.DataFrame:
    """Official classification of a race: one row per driver.

    Position is empty for drivers not classified (retired, disqualified); they
    are ordered after the classified drivers by laps completed.
    """
    res = pd.DataFrame(get("session_result", session_key=race["session_key"]))
    if res.empty:
        return res
    drivers = pd.DataFrame(get("drivers", session_key=race["session_key"]))
    res = res.merge(drivers[["driver_number", "name_acronym"]], on="driver_number", how="left")
    out = pd.DataFrame({
        "Year": race["year"],
        "Location": race["location"],
        "SessionKey": race["session_key"],
        "Driver": res["name_acronym"],
        "DriverNumber": res["driver_number"],
        "Position": pd.to_numeric(res["position"], errors="coerce").astype("Int64"),
        "Laps": pd.to_numeric(res.get("number_of_laps"), errors="coerce").astype("Int64"),
        "DNF": res.get("dnf", False).fillna(False).astype(bool),
        "DSQ": res.get("dsq", False).fillna(False).astype(bool),
    })
    out = out.sort_values(["Position", "Laps"], ascending=[True, False], na_position="last")
    out["Order"] = range(1, len(out) + 1)          # 1 = winner, then everyone after
    return out.reset_index(drop=True)


def load_seasons(years: list[int]) -> pd.DataFrame:
    """Download every finished race of the given seasons, one file per race + one combined.

    Official results are saved alongside in data/results.parquet.
    """
    frames, results, failed = [], [], []
    for year in years:
        races = list_races(year)
        print(f"\n{year}: {len(races)} races")
        for race in races:
            label = f"{year} {race['location']}"
            try:
                df = load_session_laps(race)
            except Exception as exc:          # keep going if one race has bad data
                failed.append(label)
                print(f"  ✗ {label:28} FAILED: {exc}")
                continue
            save(df, race_file_name(race))
            frames.append(df)
            try:
                results.append(load_session_results(race))
            except Exception as exc:          # results are optional; laps still useful
                print(f"  ! {label:28} no official results: {exc}")
            print(f"  ✓ {label:28} {len(df):5} laps  {df['Driver'].nunique():2} drivers  "
                  f"SC/VSC laps: {df.loc[df['IsNeutralised'], 'LapNumber'].nunique():2}  "
                  f"compounds: {','.join(sorted(df['Compound'].dropna().unique()))}")
    if failed:
        print(f"\nFailed races ({len(failed)}): {failed}")
    results = [r for r in results if not r.empty]
    if results:
        res = pd.concat(results, ignore_index=True)
        save(res, "results.parquet")
        print(f"\nOfficial results for {res['SessionKey'].nunique()} races -> data/results.parquet")
    return pd.concat(frames, ignore_index=True)


def summarise(df: pd.DataFrame) -> None:
    print(f"\nTotal: {len(df):,} laps, {df['SessionKey'].nunique()} races, "
          f"{df['Driver'].nunique()} drivers")
    print("\nLaps per compound:")
    print(df["Compound"].value_counts(dropna=False).to_string())
    print(f"\nPit-in laps: {df['IsPitInLap'].sum()}   Pit-out laps: {df['IsPitOutLap'].sum()}   "
          f"SC/VSC laps: {df['IsNeutralised'].sum()}   Missing lap times: {df['LapTimeSeconds'].isna().sum()}   "
          f"Missing track temp: {df['TrackTemp'].isna().sum()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download race laps from OpenF1.")
    parser.add_argument("--seasons", type=int, nargs="+",
                        help="Download every race of these seasons, e.g. --seasons 2023 2024")
    parser.add_argument("--year", type=int, default=2024, help="Single race: season")
    parser.add_argument("--gp", default="Bahrain",
                        help="Single race: country, city or circuit, e.g. 'Bahrain', 'Monza'")
    args = parser.parse_args()

    if args.seasons:
        df = load_seasons(args.seasons)
        path = save(df, "all_laps.parquet")
    else:
        df = load_race_laps(args.year, args.gp)
        path = save(df, f"{args.year}_{args.gp.lower().replace(' ', '_')}_R.parquet")

    summarise(df)
    print(f"\nSaved -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
