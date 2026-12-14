"""Tests for src/data.py. Run with:  python -m unittest discover -s tests -v

The API is never called: `get` is replaced by a fake that serves tiny fixtures.
"""

import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src import data

RACE = {"session_key": 1, "meeting_key": 10, "year": 2024, "location": "Testville",
        "country_name": "Testland", "circuit_short_name": "Test Ring",
        "date_start": "2024-03-02T15:00:00+00:00", "date_end": "2024-03-02T17:00:00+00:00"}


def lap(driver, n, duration, start, pit_out=False):
    return {"driver_number": driver, "lap_number": n, "lap_duration": duration,
            "date_start": start, "is_pit_out_lap": pit_out,
            "duration_sector_1": 30.0, "duration_sector_2": 30.0, "duration_sector_3": 30.0}


FIXTURES = {
    "meetings": [{"meeting_name": "Test Grand Prix"}],
    "laps": [
        lap(1, 1, 95.0, "2024-03-02T15:00:00+00:00"),
        lap(1, 2, 94.0, "2024-03-02T15:01:35+00:00"),
        lap(1, 3, 99.0, "2024-03-02T15:03:09+00:00"),            # pit in
        lap(1, 4, 110.0, "2024-03-02T15:04:48+00:00", pit_out=True),
        lap(1, 5, 93.0, "2024-03-02T15:06:38+00:00"),
        lap(44, 1, 96.0, None),                                   # no start time
        lap(44, 2, 95.0, "2024-03-02T15:01:36+00:00"),
    ],
    "stints": [
        {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 3,
         "compound": "SOFT", "tyre_age_at_start": 3},
        {"driver_number": 1, "stint_number": 2, "lap_start": 4, "lap_end": 5,
         "compound": "HARD", "tyre_age_at_start": 0},
        {"driver_number": 44, "stint_number": 1, "lap_start": 1, "lap_end": 2,
         "compound": "MEDIUM", "tyre_age_at_start": 0},
    ],
    "drivers": [
        {"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing"},
        {"driver_number": 44, "name_acronym": "HAM", "team_name": "Mercedes"},
    ],
    "pit": [{"driver_number": 1, "lap_number": 3}],
    "weather": [
        {"date": "2024-03-02T14:59:00+00:00", "air_temperature": 20.0, "track_temperature": 30.0,
         "humidity": 50.0, "rainfall": 0, "wind_speed": 1.0},
        {"date": "2024-03-02T15:04:00+00:00", "air_temperature": 21.0, "track_temperature": 32.0,
         "humidity": 49.0, "rainfall": 0, "wind_speed": 1.2},
    ],
    "race_control": [
        {"date": "2024-03-02T15:02:00+00:00", "lap_number": 2, "message": "SAFETY CAR DEPLOYED",
         "flag": None},
        {"date": "2024-03-02T15:05:00+00:00", "lap_number": 3, "message": "SAFETY CAR IN THIS LAP",
         "flag": None},
    ],
}


def fake_get(endpoint, **params):
    return FIXTURES[endpoint]


class NeutralisedLapsTest(unittest.TestCase):
    def msg(self, lap_n, text, flag=None, t="00"):
        return {"date": f"2024-01-01T15:{t}:00", "lap_number": lap_n, "message": text, "flag": flag}

    def test_safety_car_window_is_inclusive(self):
        msgs = [self.msg(10, "SAFETY CAR DEPLOYED", t="01"),
                self.msg(13, "SAFETY CAR IN THIS LAP", t="02")]
        self.assertEqual(data.neutralised_laps(msgs), {10, 11, 12, 13})

    def test_virtual_safety_car(self):
        msgs = [self.msg(5, "VIRTUAL SAFETY CAR DEPLOYED", t="01"),
                self.msg(6, "VIRTUAL SAFETY CAR ENDING", t="02")]
        self.assertEqual(data.neutralised_laps(msgs), {5, 6})

    def test_red_flag_until_resume(self):
        msgs = [self.msg(1, "RED FLAG", flag="RED", t="01"),
                self.msg(1, "TRACK CLEAR", flag="GREEN", t="02")]
        self.assertEqual(data.neutralised_laps(msgs), {1})

    def test_messages_are_sorted_by_time(self):
        msgs = [self.msg(20, "SAFETY CAR IN THIS LAP", t="09"),
                self.msg(18, "SAFETY CAR DEPLOYED", t="01")]
        self.assertEqual(data.neutralised_laps(msgs), {18, 19, 20})

    def test_no_safety_car(self):
        self.assertEqual(data.neutralised_laps([self.msg(3, "TRACK LIMITS CAR 1", t="01")]), set())


@mock.patch.object(data, "get", side_effect=fake_get)
class LoadSessionLapsTest(unittest.TestCase):
    def load(self):
        return data.load_session_laps(RACE).set_index(["Driver", "LapNumber"])

    def test_one_row_per_lap_with_names(self, _):
        df = self.load()
        self.assertEqual(len(df), 7)
        self.assertEqual(df.loc[("VER", 1), "Team"], "Red Bull Racing")
        self.assertEqual(df.loc[("HAM", 2), "EventName"], "Test Grand Prix")
        self.assertTrue((df["TotalLaps"] == 5).all())

    def test_tyre_life_counts_from_age_at_start(self, _):
        df = self.load()
        # Used softs (3 laps old) -> 4, 5, 6 ; new hards -> 1, 2
        self.assertEqual(df.loc[("VER", 1), "TyreLife"], 4)
        self.assertEqual(df.loc[("VER", 3), "TyreLife"], 6)
        self.assertEqual(df.loc[("VER", 4), "TyreLife"], 1)
        self.assertEqual(df.loc[("VER", 5), "TyreLife"], 2)
        self.assertEqual(df.loc[("VER", 4), "Compound"], "HARD")
        self.assertEqual(df.loc[("VER", 4), "Stint"], 2)

    def test_pit_and_safety_car_flags(self, _):
        df = self.load()
        self.assertTrue(df.loc[("VER", 3), "IsPitInLap"])
        self.assertTrue(df.loc[("VER", 4), "IsPitOutLap"])
        self.assertEqual(int(df["IsPitInLap"].sum()), 1)
        self.assertTrue(df.loc[("VER", 2), "IsNeutralised"])
        self.assertTrue(df.loc[("VER", 3), "IsNeutralised"])
        self.assertFalse(df.loc[("VER", 4), "IsNeutralised"])

    def test_weather_is_latest_reading_before_lap(self, _):
        df = self.load()
        self.assertEqual(df.loc[("VER", 1), "TrackTemp"], 30.0)   # 15:00 -> 14:59 reading
        self.assertEqual(df.loc[("VER", 4), "TrackTemp"], 32.0)   # 15:04:48 -> 15:04 reading
        self.assertTrue(pd.isna(df.loc[("HAM", 1), "TrackTemp"]))  # no start time -> unknown

    def test_works_without_weather(self, _):
        with mock.patch.dict(FIXTURES, {"weather": []}):
            df = data.load_session_laps(RACE)
        self.assertEqual(len(df), 7)
        self.assertTrue(df["TrackTemp"].isna().all())


class SessionResultsTest(unittest.TestCase):
    RESULTS = [
        {"driver_number": 44, "position": 2, "number_of_laps": 5, "dnf": False, "dsq": False},
        {"driver_number": 1, "position": None, "number_of_laps": 5, "dnf": False, "dsq": True},
        {"driver_number": 16, "position": 1, "number_of_laps": 5, "dnf": False, "dsq": False},
        {"driver_number": 4, "position": None, "number_of_laps": 2, "dnf": True, "dsq": False},
    ]
    DRIVERS = [{"driver_number": n, "name_acronym": a}
               for n, a in [(44, "HAM"), (1, "VER"), (16, "LEC"), (4, "NOR")]]

    def fake(self, endpoint, **params):
        return {"session_result": self.RESULTS, "drivers": self.DRIVERS}[endpoint]

    def test_order_is_classified_then_unclassified_by_laps(self):
        with mock.patch.object(data, "get", side_effect=self.fake):
            res = data.load_session_results(RACE)
        self.assertEqual(res["Driver"].tolist(), ["LEC", "HAM", "VER", "NOR"])
        self.assertEqual(res["Order"].tolist(), [1, 2, 3, 4])
        self.assertTrue(res.set_index("Driver").loc["VER", "DSQ"])
        self.assertTrue(pd.isna(res.set_index("Driver").loc["NOR", "Position"]))

    def test_no_results(self):
        with mock.patch.object(data, "get", return_value=[]):
            self.assertTrue(data.load_session_results(RACE).empty)


class FindRaceTest(unittest.TestCase):
    RACES = [dict(RACE, session_key=1),
             dict(RACE, session_key=2, location="Miami", country_name="United States",
                  circuit_short_name="Miami"),
             dict(RACE, session_key=3, location="Austin", country_name="United States",
                  circuit_short_name="Austin")]

    def test_match_by_city_and_ambiguous_country(self):
        with mock.patch.object(data, "get", return_value=self.RACES):
            self.assertEqual(data.find_race(2024, "miami")["session_key"], 2)
            with self.assertRaises(ValueError):
                data.find_race(2024, "United States")

    def test_list_races_skips_cancelled_and_future(self):
        races = [dict(RACE, session_key=1),
                 dict(RACE, session_key=2, is_cancelled=True),
                 dict(RACE, session_key=3, date_start="2999-01-01T00:00:00+00:00",
                      date_end="2999-01-01T02:00:00+00:00")]
        with mock.patch.object(data, "get", return_value=races):
            self.assertEqual([r["session_key"] for r in data.list_races(2024)], [1])


ALL_LAPS = Path(data.DATA_DIR) / "all_laps.parquet"


@unittest.skipUnless(ALL_LAPS.exists(), "run `python -m src.data --seasons 2023 2024` first")
class RealDatasetTest(unittest.TestCase):
    """Sanity checks on the downloaded 2023-24 dataset."""

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_parquet(ALL_LAPS)

    def test_no_duplicate_laps(self):
        self.assertEqual(self.df.duplicated(["SessionKey", "Driver", "LapNumber"]).sum(), 0)

    def test_expected_coverage(self):
        self.assertEqual(self.df["SessionKey"].nunique(), 46)
        self.assertGreater(len(self.df), 45_000)

    def test_values_in_range(self):
        df = self.df
        self.assertTrue((df["TyreLife"] >= 1).all())
        self.assertTrue((df["LapNumber"] >= 1).all())
        self.assertTrue(set(df["Compound"].dropna()) <=
                        {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN"})
        self.assertLess(df["LapTimeSeconds"].isna().mean(), 0.01)
        self.assertTrue(df["TrackTemp"].dropna().between(5, 70).all())

    def test_official_results(self):
        results = data.DATA_DIR / "results.parquet"
        if not results.exists():
            self.skipTest("no results.parquet")
        res = pd.read_parquet(results)
        self.assertEqual(res["SessionKey"].nunique(), 46)
        winners = res[res["Order"] == 1].set_index(["Year", "Location"])["Driver"]
        self.assertEqual(winners[(2024, "Monaco")], "LEC")
        self.assertEqual(winners[(2024, "Spa-Francorchamps")], "HAM")   # RUS disqualified
        self.assertEqual(winners[(2024, "Sakhir")], "VER")

    def test_known_race_bahrain_2024(self):
        bah = self.df[(self.df["Year"] == 2024) & (self.df["Location"] == "Sakhir")]
        self.assertEqual(len(bah), 1129)     # matches the official lap count total
        self.assertEqual(bah["LapNumber"].max(), 57)
        self.assertEqual(int(bah["IsNeutralised"].sum()), 0)


if __name__ == "__main__":
    unittest.main()
