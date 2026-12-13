"""Fast checks for Experiment 02 generation, labels, and causal features (no training)."""

import unittest

import numpy as np

from experiments.run_experiment_02 import FEATURES, window_features
from simulation.experiment_02 import (
    distance_to_polygon, generate_scenario, load_config, object_footprint, polygon_centroid, threat_label,
)


class Experiment02Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.footprint = object_footprint(cls.config)
        cls.center = polygon_centroid(cls.footprint)

    def test_polygon_distance(self):
        square = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)
        self.assertEqual(distance_to_polygon(np.array([[5.0, 5.0]]), square)[0], 0.0)
        self.assertAlmostEqual(distance_to_polygon(np.array([[13.0, 5.0]]), square)[0], 3.0)
        # The building is concave; its centroid lies on/near the outline.
        self.assertLess(distance_to_polygon(self.center[None], self.footprint)[0], 5.0)
        far = self.center + np.array([0.0, 1000.0])
        self.assertGreater(distance_to_polygon(far[None], self.footprint)[0], 900)

    def test_threat_rule_altitude_and_loiter(self):
        rule = self.config["threat_rule"]
        n = 61
        over_low = np.tile(np.r_[self.center, 50.0], (n, 1))
        self.assertTrue(threat_label(over_low, self.footprint, rule)[0]["threat"])
        far = np.tile(np.r_[self.center + [0, 600], 50.0], (n, 1))
        self.assertFalse(threat_label(far, self.footprint, rule)[0]["threat"])
        # 100-150 m away at high altitude: only the loiter condition can fire.
        p = self.center + [0, 120]
        short = np.tile(np.r_[p, 120.0], (20, 1))
        longer = np.tile(np.r_[p, 120.0], (40, 1))
        self.assertFalse(threat_label(short, self.footprint, rule)[0]["threat"])
        self.assertTrue(threat_label(longer, self.footprint, rule)[0]["loiter_hit"])

    def test_reproducible_and_paired(self):
        a = generate_scenario(self.config, 2, 7)
        b = generate_scenario(self.config, 2, 7)
        np.testing.assert_array_equal(a["truth"], b["truth"])
        for c in ("O1", "O2", "O3"):
            np.testing.assert_array_equal(a["observations"][c][2], b["observations"][c][2])
        np.testing.assert_array_equal(a["observations"]["O0"], a["truth"])
        self.assertFalse(np.array_equal(a["truth"], generate_scenario(self.config, 0, 7)["truth"]))

    def test_acoustic_has_no_altitude_and_failed_sensor_never_reports(self):
        s = generate_scenario(self.config, 0, 0)
        sensors, heard, est = s["observations"]["O3"]
        self.assertEqual(est.shape[1], 2)
        failed = [i for i, x in enumerate(sensors) if x["id"] == "N12"][0]
        self.assertFalse(heard[:, failed].any())

    def test_features_are_causal(self):
        s = generate_scenario(self.config, 0, 3)
        xy = s["observations"]["O2"][2]
        d = np.full(len(xy), np.nan)
        ok = np.isfinite(xy[:, 0])
        d[ok] = distance_to_polygon(xy[ok], self.footprint)
        before = window_features(xy, d, 60, self.center)
        xy2, d2 = xy.copy(), d.copy()
        xy2[61:] = 0.0
        d2[61:] = 0.0
        after = window_features(xy2, d2, 60, self.center)
        self.assertEqual([before[f] for f in FEATURES], [after[f] for f in FEATURES])


if __name__ == "__main__":
    unittest.main(verbosity=2)
