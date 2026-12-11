"""Tests for src/plots.py on a small synthetic race. Run with:
    python -m unittest discover -s tests -v
"""

import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import plots


def synthetic_races(n_races=2, drivers=("AAA", "BBB", "CCC"), laps=30, deg=0.05, fuel=0.03):
    """Lap time = base + deg*tyre_age - fuel*lap, one pit stop at lap 15 (SOFT -> HARD)."""
    rows = []
    for sk in range(1, n_races + 1):
        for i, d in enumerate(drivers):
            for n in range(1, laps + 1):
                stint = 1 if n <= 15 else 2
                age = n if stint == 1 else n - 15
                rows.append({
                    "Year": 2024, "EventName": f"Race {sk}", "Location": f"Loc{sk}",
                    "SessionKey": sk, "Driver": d, "LapNumber": n,
                    "LapTimeSeconds": 90 + i * 0.5 + deg * age - fuel * n,
                    "Stint": stint, "Compound": "SOFT" if stint == 1 else "HARD",
                    "TyreLife": age, "IsPitInLap": n == 15, "IsPitOutLap": n == 16,
                    "IsNeutralised": False, "TrackTemp": 30.0,
                })
    return pd.DataFrame(rows)


class FilterTest(unittest.TestCase):
    def test_representative_laps_drops_pit_sc_lap1_and_slow(self):
        df = synthetic_races(n_races=1)
        df.loc[(df["Driver"] == "AAA") & (df["LapNumber"] == 5), "IsNeutralised"] = True
        df.loc[(df["Driver"] == "BBB") & (df["LapNumber"] == 7), "LapTimeSeconds"] = 200.0
        df.loc[(df["Driver"] == "CCC") & (df["LapNumber"] == 8), "LapTimeSeconds"] = np.nan
        rep = plots.representative_laps(df)
        self.assertFalse((rep["LapNumber"] == 1).any())
        self.assertFalse(rep["IsPitInLap"].any() or rep["IsPitOutLap"].any())
        self.assertFalse(rep["IsNeutralised"].any())
        self.assertTrue(rep["LapTimeSeconds"].notna().all())
        self.assertLess(rep["LapTimeSeconds"].max(), 200)
        # 3 drivers x 30 laps, minus lap1/pit-in/pit-out (9), SC (1), slow (1), NaN (1)
        self.assertEqual(len(rep), 90 - 9 - 3)

    def test_dry_races_drops_any_race_with_wet_tyres(self):
        df = synthetic_races(n_races=2)
        df.loc[(df["SessionKey"] == 2) & (df["LapNumber"] == 3), "Compound"] = "INTERMEDIATE"
        self.assertEqual(set(plots.dry_races(df)["SessionKey"]), {1})


class AnalysisTest(unittest.TestCase):
    def test_stint_slopes_recover_known_trend(self):
        # Within a stint, tyre age and lap both rise by 1 -> slope = deg - fuel = 0.02
        slopes = plots.stint_slopes(synthetic_races(deg=0.05, fuel=0.03))
        self.assertEqual(len(slopes), 2 * 3 * 2)            # races x drivers x stints
        np.testing.assert_allclose(slopes["Slope"], 0.02, atol=1e-9)

    def test_degradation_table_shape_and_sign(self):
        table = plots.degradation_table(synthetic_races(n_races=20, fuel=0.0), min_laps=1)
        self.assertEqual(set(table["Compound"]), {"SOFT", "HARD"})
        soft = table[table["Compound"] == "SOFT"].set_index("TyreLife")["median"]
        self.assertTrue(soft.is_monotonic_increasing)       # pure wear, no fuel -> slower with age

    def test_finishing_order_and_stints(self):
        race = synthetic_races(n_races=1)
        race = race[~((race["Driver"] == "AAA") & (race["LapNumber"] > 28))]   # AAA retires
        self.assertEqual(plots.finishing_order(race), ["BBB", "CCC", "AAA"])
        stints = plots.stint_table(race).set_index(["Driver", "Stint"])
        self.assertEqual(stints.loc[("BBB", 1), "Laps"], 15)
        self.assertEqual(stints.loc[("BBB", 2), "FirstLap"], 16)
        self.assertEqual(stints.loc[("AAA", 2), "LastLap"], 28)


class FigureTest(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_tyre_strategy_draws_one_bar_per_stint(self):
        race = synthetic_races(n_races=1)
        fig = plots.plot_tyre_strategy(race)
        self.assertEqual(len(fig.axes[0].patches), 3 * 2)
        self.assertIn("Tyre strategy", fig.axes[0].get_title(loc="left"))

    def test_other_figures_render(self):
        df = synthetic_races(n_races=20)
        for fig in (plots.plot_lap_times(df[df["SessionKey"] == 1], ["AAA", "BBB"]),
                    plots.plot_degradation(df),
                    plots.plot_stint_slopes(df)):
            self.assertIsInstance(fig, plt.Figure)
            self.assertTrue(fig.axes)

    def test_unknown_compound_gets_fallback_colour(self):
        self.assertEqual(plots.color_for("UNKNOWN"), plots.UNKNOWN_COLOR)
        self.assertEqual(plots.color_for(None), plots.UNKNOWN_COLOR)


if __name__ == "__main__":
    unittest.main()
