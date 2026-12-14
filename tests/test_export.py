"""Tests for src/export_web.py. Run with:  python -m unittest discover -s tests -t . -v

The key check: using ONLY the exported JSON, a plain search (like the one the
website runs in JavaScript) must find the same best plans as Python.
"""

import json
import math
import unittest
from itertools import product

import numpy as np

from src import export_web as E
from src.features import COMPOUNDS


class HelpersTest(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(E.slug_for(2024, "Spa-Francorchamps"), "2024-spa-francorchamps")
        self.assertEqual(E.slug_for(2023, "São Paulo"), "2023-são-paulo")
        self.assertEqual(E.slug_for(2024, "Mexico City"), "2024-mexico-city")

    def test_cost_table_is_triangular_and_exact(self):
        n = 6
        cost = np.full((3, n + 1, n + 1), np.nan)
        for c, age, lap in product(range(3), range(1, n + 1), range(1, n + 1)):
            if age <= lap:
                cost[c, age, lap] = c * 100 + lap + age / 10
        out = E.cost_json(cost, n)
        self.assertEqual(list(out), COMPOUNDS)
        self.assertEqual([len(row) for row in out["SOFT"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual(out["HARD"][3][1], 200 + 4 + 0.2)       # lap 4, age 2
        self.assertFalse(any(math.isnan(v) for rows in out.values() for r in rows for v in r))


def json_plan_time(race: dict, plan) -> float:
    """Race time of a plan from the JSON alone - the website's calculation."""
    total, lap = 0.0, 1
    for comp, length in plan:
        for age in range(1, length + 1):
            total += race["cost"][comp][lap + age - 2][age - 1]
        lap += length
    return total + (len(plan) - 1) * race["pitLoss"]


def json_best(race: dict, stops: int):
    """Brute-force best plan with `stops` stops, using only the JSON's rules."""
    n, lo, hi = race["totalLaps"], race["minStint"], race["maxStint"]
    best = (math.inf, None)
    for comps in product(race["compounds"], repeat=stops + 1):
        if len(set(comps)) < 2:
            continue
        for lens in product(range(lo, n + 1), repeat=stops):
            last = n - sum(lens)
            lengths = (*lens, last)
            if last < lo or any(l > hi[c] for c, l in zip(comps, lengths)):
                continue
            plan = tuple(zip(comps, lengths))
            t = json_plan_time(race, plan)
            if t < best[0]:
                best = (t, plan)
    return best


DATA = E.OUT_DIR
HAS_EXPORT = (DATA / "races" / "index.json").exists()


@unittest.skipUnless(HAS_EXPORT, "run `python -m src.export_web` first")
class ExportedFilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = json.loads((DATA / "races" / "index.json").read_text())
        cls.bahrain = json.loads((DATA / "races" / "2024-sakhir.json").read_text())

    def test_every_index_entry_has_a_race_file(self):
        slugs = [r["slug"] for r in self.index["races"]]
        self.assertEqual(len(slugs), 41)
        self.assertEqual(len(set(slugs)), 41)
        for slug in slugs:
            self.assertTrue((DATA / "races" / f"{slug}.json").exists(), slug)

    def test_json_alone_reproduces_python_best_plans(self):
        race = self.bahrain
        for stops, key in [(1, "oneStop"), (2, "twoStop")]:
            t, plan = json_best(race, stops)
            self.assertAlmostEqual(t, race["best"][key]["time"], delta=0.01)
            # Ties within rounding may pick a different plan; its time must still match.
            self.assertAlmostEqual(json_plan_time(race, [tuple(s) for s in race["best"][key]["plan"]]),
                                   race["best"][key]["time"], delta=0.01)

    def test_winner_gap_reproducible(self):
        race = self.bahrain
        best = min(race["best"]["oneStop"]["time"], race["best"]["twoStop"]["time"])
        winner = json_plan_time(race, [tuple(s) for s in race["winner"]["plan"]])
        self.assertAlmostEqual(winner - best, race["winner"]["gap"], delta=0.01)
        self.assertEqual(race["actual"][0]["driver"], "VER")

    def test_all_files_are_strict_json(self):
        def reject(constant):
            raise ValueError(f"non-standard JSON constant {constant}")
        for path in list((DATA / "races").glob("*.json")) + [DATA / "model.json", DATA / "backtest.json"]:
            json.loads(path.read_text(), parse_constant=reject)   # no NaN / Infinity

    def test_every_race_is_complete(self):
        for entry in self.index["races"]:
            race = json.loads((DATA / "races" / f"{entry['slug']}.json").read_text())
            n = race["totalLaps"]
            for comp in COMPOUNDS:
                self.assertEqual([len(r) for r in race["cost"][comp]], list(range(1, n + 1)))
            self.assertTrue(15 < race["pitLoss"] < 35, entry["slug"])
            self.assertIsNotNone(race["best"]["oneStop"] or race["best"]["twoStop"])

    def test_model_file(self):
        model = json.loads((DATA / "model.json").read_text())
        self.assertEqual(model["races"], 41)
        self.assertEqual(set(model["curves"]), set(COMPOUNDS))
        self.assertEqual(model["curves"]["SOFT"][0], 0.0)                 # relative to a new tyre
        self.assertEqual(model["curvesByCircuit"]["Monza"]["SOFT"], [])   # no Softs at Monza 2023
        self.assertEqual(len(json.loads((DATA / "backtest.json").read_text())["rows"]), 21)


if __name__ == "__main__":
    unittest.main()
