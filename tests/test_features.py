"""Tests for src/features.py. Run with:  python -m unittest discover -s tests -t . -v"""

import unittest

import numpy as np
import pandas as pd

from src import features as F


def laps(n_races=4, drivers=6, total=50, fuel_s=3.0, wear=None, noise=0.0, seed=0):
    """Synthetic clean laps with a known fuel effect and per-compound wear rates.

    Every driver makes one stop on a different lap, so tyre age and fuel are not
    locked together (as in real races).
    """
    wear = wear or {"SOFT": 0.08, "MEDIUM": 0.04, "HARD": 0.02}
    rng = np.random.default_rng(seed)
    rows = []
    for sk in range(1, n_races + 1):
        for d in range(drivers):
            stop = 12 + 3 * d + sk                      # varied pit laps
            first, second = [("SOFT", "HARD"), ("MEDIUM", "HARD"), ("SOFT", "MEDIUM")][d % 3]
            for n in range(2, total + 1):
                comp, age = (first, n) if n <= stop else (second, n - stop)
                fuel = 1 - n / total
                t = 80 + sk + 0.3 * d + fuel_s * fuel + wear[comp] * age + rng.normal(0, noise)
                rows.append({"SessionKey": sk, "Location": f"Track {'AB'[sk % 2]}-X",
                             "Driver": f"D{d}", "LapNumber": n, "TotalLaps": total,
                             "Compound": comp, "TyreLife": age, "LapTimeSeconds": t,
                             "TrackTemp": 30 + 5 * fuel})
    return pd.DataFrame(rows)


class BuildFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.f = F.build_features(laps())

    def test_target_is_centred_per_driver_race(self):
        mean = self.f.groupby(["SessionKey", "Driver"])[F.TARGET].mean()
        np.testing.assert_allclose(mean, 0, atol=1e-9)

    def test_within_centres_features_per_driver_race(self):
        w = F.within(self.f, ["TyreLife", "FuelLoad"])
        w[["SessionKey", "Driver"]] = self.f[["SessionKey", "Driver"]]
        np.testing.assert_allclose(w.groupby(["SessionKey", "Driver"]).mean(), 0, atol=1e-9)

    def test_compound_one_hot_and_wear_interactions(self):
        f = self.f
        onehot = f[["IsSoft", "IsMedium", "IsHard"]]
        self.assertTrue((onehot.sum(axis=1) == 1).all())
        soft = f["Compound"] == "SOFT"
        np.testing.assert_array_equal(f.loc[soft, "TyreLife_Soft"], f.loc[soft, "TyreLife"])
        self.assertTrue((f.loc[~soft, "TyreLife_Soft"] == 0).all())

    def test_fuel_load_runs_from_full_to_empty(self):
        f = self.f
        self.assertAlmostEqual(f.loc[f["LapNumber"] == 50, "FuelLoad"].max(), 0.0)
        self.assertAlmostEqual(f.loc[f["LapNumber"] == 2, "FuelLoad"].min(), 1 - 2 / 50)
        self.assertTrue(f["FuelLoad"].between(0, 1).all())

    def test_track_temp_delta_is_centred_per_race(self):
        np.testing.assert_allclose(self.f.groupby("SessionKey")["TrackTempDelta"].mean(), 0, atol=1e-9)

    def test_circuit_columns(self):
        circ = F.circuit_columns(self.f)
        self.assertEqual(circ, ["Circuit_Track_A_X", "Circuit_Track_B_X"])   # spaces/dashes cleaned
        self.assertTrue((self.f[circ].sum(axis=1) == 1).all())
        self.assertEqual(F.feature_columns(self.f), F.BASE_FEATURES + circ)

    def test_no_missing_values_and_input_untouched(self):
        raw = laps()
        before = raw.copy()
        f = F.build_features(raw)
        self.assertFalse(f[F.feature_columns(f) + [F.TARGET]].isna().any().any())
        pd.testing.assert_frame_equal(raw, before)

    def test_rejects_uncleaned_data(self):
        raw = laps()
        raw.loc[0, "Compound"] = "INTERMEDIATE"
        with self.assertRaises(ValueError):
            F.build_features(raw)


class SeparationCheckTest(unittest.TestCase):
    def test_recovers_known_fuel_and_wear(self):
        f = F.build_features(laps(fuel_s=3.0, noise=0.2, n_races=8))
        coef = F.separation_check(f)
        self.assertAlmostEqual(coef["FuelLoad"], 3.0, delta=0.15)
        self.assertAlmostEqual(coef["TyreLife_Soft"], 0.08, delta=0.01)
        self.assertAlmostEqual(coef["TyreLife_Medium"], 0.04, delta=0.01)
        self.assertAlmostEqual(coef["TyreLife_Hard"], 0.02, delta=0.01)

    def test_centring_only_the_target_is_biased(self):
        # Why `within` exists: without centring the features, the fit is off.
        f = F.build_features(laps(fuel_s=3.0, noise=0.2, n_races=8))
        cols = ["IsSoft", "IsMedium", "IsHard"] + F.FE_COLUMNS[2:]
        naive, *_ = np.linalg.lstsq(f[cols].to_numpy(), f[F.TARGET].to_numpy(), rcond=None)
        self.assertGreater(abs(naive[-1] - 3.0), 0.5)                     # fuel badly off
        self.assertAlmostEqual(F.separation_check(f)["FuelLoad"], 3.0, delta=0.15)

    def test_without_fuel_feature_wear_would_look_negative(self):
        # Why FuelLoad matters: drop it and fuel burn-off hides tyre wear.
        f = F.build_features(laps(fuel_s=3.0, wear={"SOFT": 0.0, "MEDIUM": 0.0, "HARD": 0.0}))
        coef = F.separation_check(f, cols=F.FE_COLUMNS[:-1])
        self.assertTrue((coef.filter(like="TyreLife_") < 0).all())

    def test_noise_free_fit_is_exact(self):
        f = F.build_features(laps(fuel_s=2.5, wear={"SOFT": 0.1, "MEDIUM": 0.05, "HARD": 0.03}))
        coef = F.separation_check(f)
        np.testing.assert_allclose(coef[["TyreLife_Soft", "TyreLife_Medium", "TyreLife_Hard",
                                         "FuelLoad"]], [0.1, 0.05, 0.03, 2.5], atol=1e-8)


FEATURES_FILE = F.DATA_DIR / "clean_laps.parquet"


@unittest.skipUnless(FEATURES_FILE.exists(), "run `python -m src.clean` first")
class RealDatasetFeaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = F.build_features(pd.read_parquet(FEATURES_FILE))

    def test_shape_and_completeness(self):
        cols = F.feature_columns(self.f)
        self.assertEqual(len(self.f), 37_696)
        self.assertEqual(len(F.circuit_columns(self.f)), 24)
        self.assertFalse(self.f[cols + [F.TARGET]].isna().any().any())

    def test_physics_signs(self):
        coef = F.separation_check(self.f)
        self.assertTrue(2.0 < coef["FuelLoad"] < 4.5)          # ~0.03 s/kg x ~100 kg
        self.assertGreater(coef["TyreLife_Soft"], coef["TyreLife_Medium"])
        self.assertGreater(coef["TyreLife_Medium"], 0)
        self.assertGreater(coef["TyreLife_Hard"], 0)


if __name__ == "__main__":
    unittest.main()
