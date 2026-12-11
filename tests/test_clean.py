"""Tests for src/clean.py. Run with:  python -m unittest discover -s tests -t . -v"""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import clean
from tests.test_plots import synthetic_races


def race(**kw):
    df = synthetic_races(**kw)
    df["Year"] = 2024
    return df


def stint(times, start_lap=2):
    """One driver's single stint with the given lap times."""
    n = len(times)
    return pd.DataFrame({
        "SessionKey": 1, "Driver": "AAA", "Stint": 1,
        "LapNumber": range(start_lap, start_lap + n), "TyreLife": range(1, n + 1),
        "LapTimeSeconds": times,
    })


class RuleTest(unittest.TestCase):
    def test_restart_lap_is_first_green_lap_after_sc(self):
        df = race(n_races=1)
        df.loc[df["LapNumber"].between(10, 12), "IsNeutralised"] = True
        flags = clean.restart_laps(df)
        self.assertEqual(set(df.loc[flags, "LapNumber"]), {13})
        self.assertEqual(int(flags.sum()), 3)                 # every driver

    def test_restart_laps_are_per_race(self):
        df = race(n_races=2)
        df.loc[(df["SessionKey"] == 1) & (df["LapNumber"] == 30), "IsNeutralised"] = True
        # SC on race 1's last lap must not mark race 2's lap 1 as a restart
        self.assertEqual(int(clean.restart_laps(df).sum()), 0)

    def test_slow_vs_race_uses_race_median(self):
        df = race(n_races=1)
        median = df["LapTimeSeconds"].median()
        df.loc[0, "LapTimeSeconds"] = median * 1.06
        df.loc[1, "LapTimeSeconds"] = median * 1.04
        flags = clean.slow_vs_race(df)
        self.assertTrue(flags.iloc[0])
        self.assertFalse(flags.iloc[1])
        self.assertEqual(int(flags.sum()), 1)

    def test_stint_outlier_flags_a_spike(self):
        times = [90.0, 90.1, 90.0, 93.0, 90.1, 90.2, 90.1, 90.2]
        flags = clean.stint_outliers(stint(times))
        self.assertEqual(flags.tolist(), [False, False, False, True, False, False, False, False])

    def test_stint_outlier_keeps_tyre_cliff(self):
        # Steady, then losing 0.6 s more every lap: real wear, must be kept.
        times = [90.0, 90.05, 90.1, 90.15, 90.2, 90.8, 91.4, 92.0, 92.6, 93.2]
        self.assertFalse(clean.stint_outliers(stint(times)).any())

    def test_stint_outlier_keeps_fast_laps_and_short_stints(self):
        fast = [90.0, 90.1, 87.5, 90.0, 90.1, 90.2]           # fastest-lap push
        self.assertFalse(clean.stint_outliers(stint(fast)).any())
        short = [90.0, 95.0, 90.0, 90.1]                       # < 5 laps: not judged
        self.assertFalse(clean.stint_outliers(stint(short)).any())


class CleanLapsTest(unittest.TestCase):
    def setUp(self):
        self.df = race(n_races=2)
        self.df["TrackTemp"] = 30.0

    def test_each_rule_removes_what_it_should(self):
        df = self.df
        r1 = df["SessionKey"] == 1
        df.loc[r1 & (df["Driver"] == "AAA") & (df["LapNumber"] == 5), "LapTimeSeconds"] = np.nan
        df.loc[df["SessionKey"] == 2, "Compound"] = df.loc[df["SessionKey"] == 2, "Compound"].where(
            df["LapNumber"] != 20, "INTERMEDIATE")              # race 2 becomes a wet race
        df.loc[r1 & (df["LapNumber"] == 8), "IsNeutralised"] = True
        df.loc[r1 & (df["Driver"] == "BBB") & (df["LapNumber"] == 12), "TrackTemp"] = np.nan

        clean_df, report = clean.clean_laps(df)
        removed = report.set_index("rule")["removed"]
        self.assertEqual(removed["missing_lap_time"], 1)
        self.assertEqual(removed["wet_race"], 90)                # whole of race 2
        self.assertEqual(removed["lap_one"], 3)
        self.assertEqual(removed["pit_in_lap"], 3)
        self.assertEqual(removed["pit_out_lap"], 3)
        self.assertEqual(removed["neutralised"], 3)
        self.assertEqual(removed["sc_restart_lap"], 3)          # lap 9, all drivers
        self.assertEqual(removed["missing_track_temp"], 1)
        self.assertEqual(set(clean_df["SessionKey"]), {1})

    def test_report_adds_up(self):
        clean_df, report = clean.clean_laps(self.df)
        self.assertEqual(report["removed"].sum(), len(self.df) - len(clean_df))
        self.assertEqual(report["remaining"].iloc[-1], len(clean_df))
        self.assertTrue(report["remaining"].is_monotonic_decreasing)

    def test_clean_output_has_no_flagged_laps(self):
        clean_df, _ = clean.clean_laps(self.df)
        self.assertFalse(clean_df[["IsPitInLap", "IsPitOutLap", "IsNeutralised"]].any().any())
        self.assertTrue(clean_df["Compound"].isin(clean.DRY).all())
        self.assertFalse((clean_df["LapNumber"] == 1).any())


ALL_LAPS = clean.DATA_DIR / "all_laps.parquet"


@unittest.skipUnless(ALL_LAPS.exists(), "run `python -m src.data --seasons 2023 2024` first")
class RealDatasetCleanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_parquet(ALL_LAPS)
        cls.clean, cls.report = clean.clean_laps(cls.raw)

    def test_only_dry_racing_laps_remain(self):
        c = self.clean
        self.assertTrue(c["Compound"].isin(clean.DRY).all())
        self.assertFalse(c[["IsPitInLap", "IsPitOutLap", "IsNeutralised"]].any().any())
        self.assertTrue(c["LapTimeSeconds"].notna().all() and c["TrackTemp"].notna().all())
        self.assertEqual(c["SessionKey"].nunique(), 41)          # 46 races minus 5 wet ones

    def test_keeps_most_laps_and_no_rule_dominates(self):
        self.assertGreater(len(self.clean) / len(self.raw), 0.65)
        non_wet = self.report[self.report["rule"] != "wet_race"]
        self.assertTrue((non_wet["removed_pct"] < 5).all())

    def test_no_lap_far_from_its_stint(self):
        gap = self.clean["LapTimeSeconds"] - self.clean.groupby(
            ["SessionKey", "Driver", "Stint"])["LapTimeSeconds"].transform("median")
        self.assertLess(gap.max(), 6.0)


if __name__ == "__main__":
    unittest.main()
