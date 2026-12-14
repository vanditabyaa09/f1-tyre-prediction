"""Tests for src/model.py. Run with:  python -m unittest discover -s tests -t . -v"""

import tempfile
import unittest
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import model as M
from src.features import TARGET, build_features
from tests.test_features import laps


def synthetic(n_races=8, cliff=0.0, noise=0.15, seed=0, **kw):
    """Feature-ready synthetic races. Optional tyre 'cliff': extra loss after 15 laps."""
    raw = laps(n_races=n_races, noise=noise, seed=seed, **kw)
    rng = np.random.default_rng(seed + 1)
    raw["TrackTemp"] = 30 + rng.normal(0, 2, len(raw))           # independent of fuel
    raw["LapTimeSeconds"] += cliff * np.clip(raw["TyreLife"] - 15, 0, None) ** 2
    raw["Year"] = np.where(raw["SessionKey"] <= n_races // 2, 2023, 2024)
    return build_features(raw)


class LinearFETest(unittest.TestCase):
    def test_recovers_known_wear_and_fuel(self):
        m = M.LinearFE().fit(synthetic(noise=0.1))
        self.assertAlmostEqual(m.coef_["FuelLoad"], 3.0, delta=0.1)
        rates = m.wear_rates()
        self.assertAlmostEqual(rates["SOFT"], 0.08, delta=0.005)
        self.assertAlmostEqual(rates["MEDIUM"], 0.04, delta=0.005)
        self.assertAlmostEqual(rates["HARD"], 0.02, delta=0.005)
        self.assertAlmostEqual(m.coef_["TrackTempDelta"], 0.0, delta=0.02)   # no true effect

    def test_prediction_shape(self):
        df = synthetic()
        self.assertEqual(M.LinearFE().fit(df).predict(df).shape, (len(df),))


class CircuitWearTest(unittest.TestCase):
    def setUp(self):
        df = synthetic(n_races=10, noise=0.1)
        # Track A wears tyres 0.05 s/lap faster than the compound rate
        a = df["Location"] == "Track A-X"
        df.loc[a, "LapTimeSeconds"] += 0.05 * df.loc[a, "TyreLife"]
        self.df = build_features(df.drop(columns=[c for c in df.columns if c.startswith(
            ("Is", "TyreLife_", "Circuit_", "FuelLoad", "TrackTempDelta", TARGET))]))

    def test_learns_extra_wear_for_harsh_circuit(self):
        m = M.LinearFE(circuit_wear=True, ridge=1.0).fit(self.df)
        extra = m.circuit_extra_wear()
        self.assertAlmostEqual(extra["Track A-X"] - extra["Track B-X"], 0.05, delta=0.01)
        rates_a, rates_b = m.wear_rates("Track A-X"), m.wear_rates("Track B-X")
        self.assertAlmostEqual(rates_a["SOFT"] - rates_b["SOFT"], 0.05, delta=0.01)

    def test_ridge_shrinks_towards_global(self):
        weak = M.LinearFE(circuit_wear=True, ridge=1.0).fit(self.df).circuit_extra_wear()
        strong = M.LinearFE(circuit_wear=True, ridge=1e9).fit(self.df).circuit_extra_wear()
        self.assertLess(strong.abs().max(), 0.1 * weak.abs().max())

    def test_unseen_circuit_gets_global_rate(self):
        m = M.LinearFE(circuit_wear=True).fit(self.df)
        self.assertEqual(m.wear_rates("Nowhere"), m.wear_rates())
        new = self.df.head(20).copy()
        new["Location"] = "Nowhere"
        base = M.LinearFE(cols=m.cols)
        base.coef_ = m.coef_[m.cols]
        np.testing.assert_allclose(m.predict(new), base.predict(new))


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.df = synthetic()

    def test_centre_zeroes_each_driver_race(self):
        pred = np.arange(len(self.df), dtype=float)
        c = pd.Series(M.centre(pred, self.df)).groupby(
            [self.df["SessionKey"].values, self.df["Driver"].values]).mean()
        np.testing.assert_allclose(c, 0, atol=1e-9)

    def test_baseline_error_is_mean_absolute_target(self):
        res = M.evaluate(self.df, M.race_splits(self.df, 4), lambda: [M.Baseline()])
        expected = np.mean([self.df.iloc[te][TARGET].abs().mean()
                            for _, te in M.race_splits(self.df, 4)])
        self.assertAlmostEqual(res["MAE"].mean(), expected, places=9)

    def test_one_row_per_model_and_fold(self):
        res = M.evaluate(self.df, M.race_splits(self.df, 4))
        self.assertEqual(len(res), 4 * len(M.make_models()))
        self.assertEqual(set(res["model"]), {m.name for m in M.make_models()})

    def test_splits_never_share_a_race(self):
        for tr, te in list(M.race_splits(self.df, 4)) + list(M.season_split(self.df)):
            self.assertFalse(set(self.df.iloc[tr]["SessionKey"]) & set(self.df.iloc[te]["SessionKey"]))

    def test_season_split_trains_on_2023_only(self):
        (tr, te), = M.season_split(self.df)
        self.assertEqual(set(self.df.iloc[tr]["Year"]), {2023})
        self.assertEqual(set(self.df.iloc[te]["Year"]), {2024})

    def test_leak_guard(self):
        idx = np.arange(len(self.df))
        with self.assertRaises(AssertionError):
            M.evaluate(self.df, [(idx, idx)])


class BoostedFETest(unittest.TestCase):
    def test_learns_a_tyre_cliff_the_line_misses(self):
        df = synthetic(n_races=10, cliff=0.02)
        res = M.summarise(M.evaluate(df, M.race_splits(df, 5)))
        self.assertLess(res.loc[M.BoostedFE.name, "MAE"], 0.85 * res.loc[M.LinearFE.name, "MAE"])
        self.assertLess(res.loc[M.LinearFE.name, "MAE"], res.loc[M.Baseline.name, "MAE"])

    def test_handles_unseen_circuit_without_warnings(self):
        df = synthetic()
        m = M.BoostedFE(max_iter=20).fit(df)
        new = df.head(50).copy()
        new["Location"] = "Brand New Circuit"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pred = m.predict(new)
        self.assertTrue(np.isfinite(pred).all())

    def test_deterministic_and_saveable(self):
        df = synthetic()
        a = M.BoostedFE(max_iter=30).fit(df).predict(df)
        b = M.BoostedFE(max_iter=30).fit(df)
        np.testing.assert_array_equal(a, b.predict(df))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.joblib"
            joblib.dump(b, path)
            np.testing.assert_array_equal(a, joblib.load(path).predict(df))


class CurvesTest(unittest.TestCase):
    def test_linear_curve_is_rate_times_age(self):
        df = synthetic()
        m = M.LinearFE().fit(df)
        curves = M.degradation_curves(m, df)
        for comp, rate in m.wear_rates().items():
            c = curves[curves["Compound"] == comp]
            self.assertEqual(c["Delta"].iloc[0], 0.0)
            np.testing.assert_allclose(c["Delta"], rate * (c["TyreLife"] - 1), atol=1e-9)

    def test_compound_without_laps_is_skipped(self):
        df = synthetic()
        df = df[df["Compound"] != "SOFT"]
        curves = M.degradation_curves(M.LinearFE().fit(df), df)
        self.assertEqual(set(curves["Compound"]), {"MEDIUM", "HARD"})

    def test_curves_stop_at_data_coverage(self):
        df = synthetic()
        curves = M.degradation_curves(M.LinearFE().fit(df), df)
        for comp, c in curves.groupby("Compound"):
            cap = int(df.loc[df["Compound"] == comp, "TyreLife"].quantile(0.95))
            self.assertEqual(c["TyreLife"].max(), cap)


FEATURES = M.DATA_DIR / "features.parquet"


@unittest.skipUnless(FEATURES.exists(), "run `python -m src.features` first")
class RealDataModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_parquet(FEATURES)
        cls.summary = M.summarise(M.evaluate(cls.df, M.race_splits(cls.df)))

    def test_models_beat_baseline_clearly(self):
        s = self.summary["MAE"]
        self.assertLess(s[M.LinearFE.name], 0.7 * s[M.Baseline.name])
        self.assertLessEqual(s[M.BoostedFE.name], s[M.LinearFE.name])
        self.assertLess(s[M.BoostedFE.name], 0.5)                 # under half a second per lap

    def test_wear_rates_are_physical(self):
        rates = M.LinearFE().fit(self.df).wear_rates()
        self.assertGreater(rates["SOFT"], rates["MEDIUM"])
        self.assertGreater(rates["MEDIUM"], 0)
        self.assertGreater(rates["HARD"], 0)


if __name__ == "__main__":
    unittest.main()
