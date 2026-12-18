"""Check the displayed period units and their corresponding axis limits."""

import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from luyten.periodogram import PeriodFit
from luyten.plotting import plot_period_fit


class PeriodPlotTests(unittest.TestCase):
    def test_periodogram_zoom_and_phase_fold_labels(self):
        frequencies = np.linspace(0.5, 24, 101)
        fit = PeriodFit(
            power=np.zeros(len(frequencies)), phase=np.array([0.1, 0.5]),
            aligned=np.array([14, 14.1]), intercepts=np.array([14]),
            summary={
                "offsets": False, "frequency_cpd": 9.792526,
                "candidate_rotation_h": 4.901697, "baseline_mean": 14,
                "sin_coefficient": 0.1, "cos_coefficient": 0.1,
            },
        )
        self.addCleanup(plt.close, "all")
        for rotation_axis, zoom, limits, label in (
            (True, (4, 6), (4, 6), "Candidate rotational"),
            (False, (4, 6), (2, 3), "Photometric"),
            (True, None, (2, 96), "Candidate rotational"),
            (False, None, (1, 48), "Photometric"),
        ):
            with self.subTest(rotation_axis=rotation_axis, zoom=zoom):
                with patch("luyten.plotting._save_figure") as save:
                    plot_period_fit(
                        fit, frequencies, np.array([0.01, 0.02]),
                        np.array([1, 1]),
                        Path("."), domain=zoom, rotation_axis=rotation_axis,
                        show=False,
                    )
                periodogram, phase_fold = [
                    call.args[0].axes[0] for call in save.call_args_list
                ]
                self.assertEqual(periodogram.get_xlim(), limits)
                self.assertIn(label, periodogram.get_xlabel())
                self.assertIn("Rotational phase", phase_fold.get_xlabel())
