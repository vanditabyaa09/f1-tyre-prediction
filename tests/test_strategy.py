"""Tests for src/strategy.py. Run with:  python -m unittest discover -s tests -t . -v

Most tests use a fake model with a known lap-time formula, so the best
strategy can be worked out by hand and compared with what the search finds.
"""

import unittest
from itertools import product

import numpy as np
import pandas as pd

from src import strategy as S
from src.features import COMPOUNDS


class FakeModel:
    """lap time = wear[compound] * tyre age + fuel * fuel load (+ compound offset)."""

    def __init__(self, wear=None, fuel=3.0, offset=None):
        self.wear = wear or {"SOFT": 0.10, "MEDIUM": 0.06, "HARD": 0.03}
        self.fuel = fuel
        self.offset = offset or {"SOFT": -0.5, "MEDIUM": -0.2, "HARD": 0.0}

    def predict(self, df):
        w = df["Compound"].map(self.wear).to_numpy()
        o = df["Compound"].map(self.offset).to_numpy()
        return w * df["TyreLife"].to_numpy() + o + self.fuel * df["FuelLoad"].to_numpy()

    def lap(self, comp, age, lap, total):
        return self.wear[comp] * age + self.offset[comp] + self.fuel * (1 - lap / total)


RACE = pd.DataFrame({"Location": ["Testville"] * 3, "TrackTemp": [30.0, 32.0, 34.0]})
NO_LIMIT = {c: 999 for c in COMPOUNDS}


def setup(model=None, total=20):
    model = model or FakeModel()
    cost = S.lap_cost_table(model, RACE, total)
    return model, cost, S.stint_cost_table(cost)


class CostTableTest(unittest.TestCase):
    def test_lap_cost_matches_formula(self):
        model, cost, _ = setup(total=12)
        for ci, comp in enumerate(COMPOUNDS):
            for lap in range(1, 13):
                for age in range(1, lap + 1):
                    self.assertAlmostEqual(cost[ci, age, lap], model.lap(comp, age, lap, 12))
        self.assertTrue(np.isnan(cost[0, 5, 3]))        # tyre older than the race: impossible

    def test_stint_cost_is_sum_of_its_laps(self):
        _, cost, stint = setup(total=15)
        for ci, start, length in [(0, 1, 15), (1, 4, 6), (2, 15, 1), (2, 7, 9)]:
            expected = sum(cost[ci, a, start + a - 1] for a in range(1, length + 1))
            self.assertAlmostEqual(stint[ci, start, length], expected)

    def test_plan_time_equals_lap_by_lap_sum(self):
        _, cost, stint = setup(total=20)
        for plan in [(("SOFT", 8), ("HARD", 12)), (("MEDIUM", 6), ("SOFT", 7), ("HARD", 7))]:
            self.assertAlmostEqual(S.plan_time(plan, stint, 22.0),
                                   S.lap_series(plan, cost, 22.0).sum())

    def test_pit_loss_lands_on_pit_in_laps(self):
        _, cost, _ = setup(total=20)
        plan = (("SOFT", 8), ("HARD", 12))
        with_loss = S.lap_series(plan, cost, 25.0)
        no_loss = S.lap_series(plan, cost, 0.0)
        diff = with_loss - no_loss
        self.assertEqual(np.flatnonzero(diff).tolist(), [7])     # lap 8 = index 7
        self.assertAlmostEqual(diff[7], 25.0)


class EnumerateTest(unittest.TestCase):
    def test_every_plan_is_legal(self):
        plans = list(S.enumerate_plans(30, {"SOFT": 12, "MEDIUM": 18, "HARD": 25}, min_stint=5))
        self.assertTrue(plans)
        for plan in plans:
            self.assertEqual(sum(n for _, n in plan), 30)
            self.assertIn(len(plan), (2, 3))
            self.assertGreaterEqual(len({c for c, _ in plan}), 2)        # two compounds rule
            for comp, n in plan:
                self.assertGreaterEqual(n, 5)
                self.assertLessEqual(n, {"SOFT": 12, "MEDIUM": 18, "HARD": 25}[comp])

    def test_matches_brute_force_count(self):
        total, min_stint = 16, 3
        brute = 0
        for k in (2, 3):
            for comps in product(COMPOUNDS, repeat=k):
                if len(set(comps)) < 2:
                    continue
                for lens in product(range(min_stint, total + 1), repeat=k):
                    brute += sum(lens) == total
        self.assertEqual(len(list(S.enumerate_plans(total, NO_LIMIT, min_stint))), brute)

    def test_no_duplicates(self):
        plans = list(S.enumerate_plans(25, NO_LIMIT))
        self.assertEqual(len(plans), len(set(plans)))


class SearchTest(unittest.TestCase):
    def test_finds_the_true_optimum(self):
        _, cost, stint = setup(total=24)
        plans = S.search(stint, 24, 20.0, NO_LIMIT)
        brute = min(S.lap_series(p, cost, 20.0).sum() for p in S.enumerate_plans(24, NO_LIMIT))
        self.assertAlmostEqual(plans["Time"].iloc[0], brute)
        self.assertEqual(plans["GapToBest"].iloc[0], 0.0)
        self.assertTrue(plans["Time"].is_monotonic_increasing)

    def test_symmetric_wear_splits_the_race_in_half(self):
        # Equal compounds, no fuel: the best one-stop pits at half distance.
        model = FakeModel(wear={c: 0.1 for c in COMPOUNDS}, fuel=0.0,
                          offset={c: 0.0 for c in COMPOUNDS})
        _, _, stint = setup(model, total=30)
        one = S.search(stint, 30, 20.0, NO_LIMIT).query("Stops == 1")
        self.assertEqual([n for _, n in one["Plan"].iloc[0]], [15, 15])

    def test_pit_loss_decides_number_of_stops(self):
        _, _, stint = setup(FakeModel(wear={"SOFT": 0.3, "MEDIUM": 0.25, "HARD": 0.2}), total=40)
        cheap = S.search(stint, 40, 1.0, NO_LIMIT)
        costly = S.search(stint, 40, 60.0, NO_LIMIT)
        self.assertEqual(cheap["Stops"].iloc[0], 2)      # heavy wear, cheap stops -> 2 stops
        self.assertEqual(costly["Stops"].iloc[0], 1)     # expensive stops -> 1 stop

    def test_describe(self):
        self.assertEqual(S.describe((("SOFT", 17), ("HARD", 20), ("SOFT", 20))),
                         "S 17 → H 20 → S 20  (pit laps 17, 37)")
        self.assertEqual(S.describe((("MEDIUM", 28), ("HARD", 29))), "M 28 → H 29  (pit lap 28)")


def raw_race(stops=None, sc_laps=(), red_flag_lap=None, drivers=("AAA", "BBB", "CCC", "DDD"),
             total=20, base=90.0, sk=1, location="Testville"):
    """Raw laps; stops = {driver: [pit lap, ...]} with pit-in +5 s and pit-out +15 s."""
    stops = stops or {}
    rows = []
    for i, d in enumerate(drivers):
        stint = 1
        for n in range(1, total + 1):
            pit_in = n in stops.get(d, [])
            pit_out = (n - 1) in stops.get(d, [])
            if pit_out:
                stint += 1
            t = base + i * 0.1 + (5.0 if pit_in else 0) + (15.0 if pit_out else 0)
            if n == red_flag_lap:
                t, pit_in = 1500.0, True
            rows.append({"SessionKey": sk, "Location": location, "Driver": d, "LapNumber": n,
                         "LapTimeSeconds": t, "IsPitInLap": pit_in, "IsPitOutLap": pit_out,
                         "IsNeutralised": n in sc_laps, "Stint": stint,
                         "Compound": "SOFT" if stint % 2 else "HARD"})
    return pd.DataFrame(rows)


class PitLossTest(unittest.TestCase):
    def test_loss_is_extra_time_of_the_two_pit_laps(self):
        raw = raw_race(stops={d: [8] for d in ("AAA", "BBB", "CCC", "DDD")})
        clean = raw[~raw["IsPitInLap"] & ~raw["IsPitOutLap"]]
        losses = S.pit_stop_losses(raw, clean)
        self.assertEqual(len(losses), 4)
        np.testing.assert_allclose(losses["Loss"], 20.0)           # +5 s in, +15 s out

    def test_safety_car_stops_are_excluded(self):
        raw = raw_race(stops={"AAA": [8], "BBB": [12]}, sc_laps=(12, 13))
        clean = raw[~raw["IsPitInLap"] & ~raw["IsPitOutLap"]]
        self.assertEqual(S.pit_stop_losses(raw, clean)["Driver"].tolist(), ["AAA"])

    def test_falls_back_when_a_race_has_too_few_stops(self):
        stops = pd.DataFrame({"SessionKey": [1, 1, 2, 2, 2, 2, 3],
                              "Location": ["A", "A", "A", "A", "A", "A", "B"],
                              "Loss": [30, 30, 20, 20, 20, 20, 99]})
        loss, source = S.pit_loss_for(stops, 1, "A")
        self.assertEqual((loss, source.split(",")[0]), (20.0, "this circuit"))
        loss, source = S.pit_loss_for(stops, 3, "B")
        self.assertTrue(source.startswith("all races"))


class ActualStrategyTest(unittest.TestCase):
    def test_red_flag_pit_entries_are_not_stops(self):
        drivers = tuple(f"D{i:02d}" for i in range(10))
        raw = raw_race(stops={"D00": [12]}, red_flag_lap=5, drivers=drivers)
        stops = S.strategy_stops(raw)
        self.assertEqual(stops["D00"], 1)
        self.assertEqual(stops["D05"], 0)

    def test_safety_car_mass_stops_still_count(self):
        drivers = tuple(f"D{i:02d}" for i in range(10))
        raw = raw_race(stops={d: [9] for d in drivers}, sc_laps=(8, 9, 10), drivers=drivers)
        self.assertTrue((S.strategy_stops(raw) == 1).all())

    def test_actual_plans_in_finishing_order(self):
        raw = raw_race(stops={"AAA": [8], "BBB": [6, 13], "CCC": [10], "DDD": [10]})
        actual = S.actual_plans(raw).set_index("Driver")
        self.assertEqual(actual.loc["AAA", "Pos"], 1)                     # fastest base pace
        self.assertEqual(actual.loc["BBB", "Stops"], 2)
        self.assertEqual(actual.loc["BBB", "Plan"], (("SOFT", 6), ("HARD", 7), ("SOFT", 7)))
        self.assertTrue(actual["Comparable"].all() and actual["Finished"].all())


class OfficialResultsTest(unittest.TestCase):
    def test_official_order_overrides_lap_times(self):
        raw = raw_race(stops={"AAA": [8], "BBB": [8], "CCC": [10], "DDD": [10]})
        results = pd.DataFrame({"SessionKey": 1, "Driver": ["CCC", "AAA", "DDD", "BBB"],
                                "Order": [1, 2, 3, 4]})
        self.assertEqual(S.classification(raw), ["AAA", "BBB", "CCC", "DDD"])   # by lap times
        self.assertEqual(S.classification(raw, results), ["CCC", "AAA", "DDD", "BBB"])
        self.assertEqual(S.actual_plans(raw, results)["Driver"].iloc[0], "CCC")

    def test_falls_back_when_race_has_no_results(self):
        raw = raw_race(stops={"AAA": [8]})
        other = pd.DataFrame({"SessionKey": 99, "Driver": ["DDD"], "Order": [1]})
        self.assertEqual(S.classification(raw, other), S.classification(raw))

    def test_classified_driver_without_laps_is_skipped(self):
        raw = raw_race(stops={d: [8] for d in ("AAA", "BBB", "CCC", "DDD")})
        results = pd.DataFrame({"SessionKey": 1, "Driver": ["ZZZ", "AAA", "BBB", "CCC", "DDD"],
                                "Order": [1, 2, 3, 4, 5]})
        self.assertEqual(S.actual_plans(raw, results)["Driver"].tolist(), ["AAA", "BBB", "CCC", "DDD"])

    def test_zero_stop_is_not_comparable(self):
        raw = raw_race(stops={"BBB": [8]})          # AAA never pits: one stint
        actual = S.actual_plans(raw).set_index("Driver")
        self.assertFalse(actual.loc["AAA", "Comparable"])
        self.assertTrue(actual.loc["BBB", "Comparable"])


FEATURES = S.DATA_DIR / "features.parquet"


@unittest.skipUnless(FEATURES.exists(), "run the pipeline (src.data, src.clean, src.features) first")
class RealRaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = S.simulate(2024, "Sakhir", make_figures=False)

    def test_bahrain_2024(self):
        r = self.r
        self.assertEqual(r["total_laps"], 57)
        self.assertTrue(15 < r["pit_loss"] < 35)
        self.assertEqual(set(r["plans"]["Stops"]), {1, 2})
        self.assertGreater(len(r["plans"]), 5000)
        win = r["actual"].iloc[0]
        self.assertEqual((win["Driver"], win["Stops"]), ("VER", 2))
        self.assertLess(r["winner"]["GapToBest"], 10)      # real winning plan rated near-optimal

    def test_best_plan_respects_rules(self):
        best = self.r["plans"]["Plan"].iloc[0]
        self.assertEqual(sum(n for _, n in best), 57)
        self.assertGreaterEqual(len({c for c, _ in best}), 2)


if __name__ == "__main__":
    unittest.main()
