# -*- coding: utf-8 -*-
"""Юнит-тесты логики задачи «Сезонные окна RABASAR»."""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

SAR_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEASON_CODE = os.path.join(SAR_ROOT, "Сезонные_окна_RABASAR", "code")
for p in (SAR_ROOT, SEASON_CODE):
    if p not in sys.path:
        sys.path.insert(0, p)

from analyze_season_coldstart import run_sar_only_causal_detector, make_fire_mask
from render_seasonal_visuals import sar_false_color_rgb


class SeasonalWindowsTests(unittest.TestCase):
    def test_sar_only_detector_transitions_and_anomaly_rejection(self) -> None:
        # Зима -> сход снега (голые палки) -> вегетация -> одиночный заморозок -> вегетация -> осень -> зима
        cr = np.array([-6.6, -6.5, -5.0, -4.9, -5.4, -5.4, -5.5, -5.6, -5.4, -4.8, -4.7, -6.3, -6.5])
        vh = np.array([-16.8, -16.5, -14.0, -13.9, -14.8, -14.6, -14.5, -17.5, -14.6, -13.8, -14.0, -16.9, -17.0])
        st = run_sar_only_causal_detector(cr, vh)
        self.assertEqual(st[0], "winter_snow")
        self.assertEqual(st[2], "bare_trees")
        self.assertEqual(st[5], "summer_veg")
        # Одиночная просадка -3 дБ на индексе 7 должна ловиться как аномалия, не ломая сезон на индексе 8
        self.assertEqual(st[7], "weather_anomaly_drop")
        self.assertEqual(st[8], "summer_veg")
        self.assertEqual(st[10], "bare_trees")
        self.assertEqual(st[11], "winter_snow")

    def test_fire_mask_disjoint_and_nonempty(self) -> None:
        burn, ring, (edge_in, edge_out) = make_fire_mask(256, 256)
        self.assertGreater(int(burn.sum()), 1000)
        self.assertGreater(int(ring.sum()), 1000)
        self.assertEqual(int((burn & ring).sum()), 0)
        self.assertEqual(int((edge_in & edge_out).sum()), 0)
        self.assertTrue(np.all(burn[edge_in]))
        self.assertTrue(np.all(~burn[edge_out]))

    def test_false_color_rgb_bounds(self) -> None:
        vv = np.array([[0.0, 1e-8, 0.1, 10.0]], dtype=np.float32)
        vh = np.array([[0.0, 1e-9, 0.03, 5.0]], dtype=np.float32)
        rgb = sar_false_color_rgb(vv, vh)
        self.assertEqual(rgb.shape, (1, 4, 3))
        self.assertTrue(np.all(np.isfinite(rgb)))
        self.assertGreaterEqual(float(rgb.min()), 0.0)
        self.assertLessEqual(float(rgb.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
