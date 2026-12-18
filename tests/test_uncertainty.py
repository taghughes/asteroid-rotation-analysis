"""Regression tests for ranked peaks and uncertainty calculations."""

import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.table import Table

from luyten.geometry import (
    apply_geometry,
    load_observations,
    match_ephemerides,
)
from luyten.periodogram import search_period
from luyten.photometry import (
    CORRECTED_JD,
    HG_MAGNITUDE,
    prepare_photometry,
)
from luyten.uncertainty import (
    _basis,
    _candidate_indices,
    _fit,
    _improvement,
    _rank_candidate_peaks,
    _refine_local,
    analyze_uncertainty,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class CandidatePeakTests(unittest.TestCase):
    def test_rising_left_and_falling_right_edges_are_excluded(self):
        self.assertEqual(_candidate_indices(np.array([0., 1., 2., 1.])), [2])

    def test_true_boundary_maxima_are_kept(self):
        gain = np.array([3., 1., 0., 2.])
        self.assertEqual(_candidate_indices(gain), [0, 3])

    def test_plateaux_contribute_at_most_one_candidate(self):
        for gain, expected in (
            ([5., 5., 3., 1., 1.], [0]),
            ([1., 1., 3., 5., 5.], [4]),
            ([1., 3., 3., 3., 1.], [2]),
            ([1., 1., 1.], []),
        ):
            with self.subTest(gain=gain):
                self.assertEqual(_candidate_indices(np.array(gain)), expected)

    def test_boundary_solution_is_labeled(self):
        times = np.random.default_rng(14).uniform(0, 4, 32)
        frequencies = np.linspace(6.0, 6.1, 11)
        magnitudes = 14 + np.sin(2 * np.pi * 5.98 * times)
        sigma = np.ones(len(times))
        _, sine, cosine = _basis(times, sigma, frequencies)
        gain = _improvement(magnitudes, sigma, sine, cosine)
        null_chi2 = np.sum((magnitudes - magnitudes.mean()) ** 2)
        chi_min = _fit(frequencies[0], times, magnitudes, sigma)[0]
        peaks = _rank_candidate_peaks(
            frequencies, gain, times, magnitudes, sigma, null_chi2, chi_min
        )
        self.assertEqual(len(peaks), 1)
        self.assertTrue(peaks.iloc[0]["search_boundary"])
        self.assertEqual(peaks.iloc[0]["frequency_cpd"], frequencies[0])

    def test_archived_aliases_are_distinct_and_ranked_after_refinement(self):
        observations = load_observations(DATA_DIR / "calibrated_photometry.csv")
        ephemerides = Table.read(
            DATA_DIR / "horizons_ephemerides.ecsv", format="ascii.ecsv"
        )
        geometry = match_ephemerides(
            observations["Julian Date"].to_numpy(float), ephemerides
        )
        processed, _ = apply_geometry(observations, geometry, 0.15)
        data = StringIO(processed.to_csv(index=False, float_format="%.10f"))
        frame = prepare_photometry(pd.read_csv(data), 0.15, 0.10)
        times = frame[CORRECTED_JD].to_numpy(float)
        result = analyze_uncertainty(
            times - times.min(), frame[HG_MAGNITUDE],
            frame["Fitting sigma mag"], frame["Set"],
            np.linspace(0.5, 24, 32001),
            slope=0.15, error_floor=0.10, n_sim=2, seed=1964,
        )
        peaks = result.tables["candidate_peaks"]
        self.assertEqual(len(peaks), 15)
        self.assertTrue(peaks["frequency_cpd"].is_unique)
        self.assertTrue(peaks["delta_chi2"].is_monotonic_increasing)
        self.assertAlmostEqual(peaks.iloc[0]["period_h"], 4.901697, places=6)
        self.assertAlmostEqual(peaks.iloc[1]["period_h"], 95.53155, places=4)
        self.assertFalse(np.isclose(peaks["period_h"], 95.85921, rtol=0,
                                    atol=1e-4).any())


class UncertaintyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(99)
        self.times = np.sort(rng.uniform(0, 4, 36))
        self.sigma = np.linspace(0.04, 0.06, len(self.times))
        self.groups = np.repeat([1, 2, 3], 12)
        self.magnitudes = (
            14 + 0.4 * np.sin(2 * np.pi * 6.2 * self.times)
            + 0.6 * self.sigma * rng.standard_normal(len(self.times))
        )
        self.frequencies = np.linspace(4.7, 8.0, 301)

    def analyze(self, n_sim=24, **overrides):
        inputs = {
            "times": self.times, "magnitudes": self.magnitudes,
            "sigma": self.sigma, "groups": self.groups,
            "frequencies": self.frequencies,
        }
        inputs.update(overrides)
        return analyze_uncertainty(
            **inputs, slope=0.15, error_floor=0.10, n_sim=n_sim, seed=1964,
        )

    def test_simulations_repeat_and_respect_original_basin(self):
        first, second = self.analyze(), self.analyze()
        for name, table in first.tables.items():
            pd.testing.assert_frame_equal(table, second.tables[name])
        np.testing.assert_array_equal(first.profile_periods,
                                      second.profile_periods)
        np.testing.assert_array_equal(first.profile_delta_chi2,
                                      second.profile_delta_chi2)
        trials = first.tables["monte_carlo_trials"]
        counts = trials.groupby("noise_model").size().to_dict()
        self.assertEqual(counts, {"adopted_sigma": 24, "residual_scaled": 24})
        diagnostics = first.tables["fit_diagnostics"].iloc[0]
        low, high = diagnostics["basin_lower_h"], diagnostics["basin_upper_h"]
        self.assertTrue(trials["local_period_h"].between(low, high).all())
        global_in_basin = trials["global_period_h"].between(low, high)
        np.testing.assert_array_equal(trials["global_in_original_basin"],
                                      global_in_basin)
        summary = first.tables["monte_carlo_summary"].set_index("noise_model")
        for name, simulated in trials.groupby("noise_model"):
            self.assertEqual(
                summary.loc[name, "global_outside_count"],
                (~simulated["global_in_original_basin"]).sum(),
            )
        intervals = first.tables["period_uncertainty_summary"]
        best = intervals["best_period_h"]
        self.assertTrue((intervals["lower_h"] < best).all())
        self.assertTrue((best < intervals["upper_h"]).all())
        omissions = first.tables["leave_one_set_out"]
        self.assertEqual(omissions["omitted_set"].tolist(), [1, 2, 3])
        self.assertTrue(omissions["local_period_h"].between(low, high).all())

    def test_projection_agrees_with_direct_weighted_fit(self):
        frequencies = self.frequencies[[0, 35, 136, 250, 300]]
        constant, sine, cosine = _basis(self.times, self.sigma, frequencies)
        weighted = self.magnitudes / self.sigma
        null_chi2 = np.sum((weighted - constant * (constant @ weighted)) ** 2)
        gain = _improvement(self.magnitudes, self.sigma, sine, cosine)
        direct = [
            _fit(frequency, self.times, self.magnitudes, self.sigma)[0]
            for frequency in frequencies
        ]
        np.testing.assert_allclose(null_chi2 - gain, direct, atol=1e-9)

    def test_local_optimizer_never_leaves_basin_at_either_edge(self):
        grid = np.linspace(5.9, 6.5, 7)
        edges = (1, 5)
        for index, signal_frequency in ((1, 5.97), (5, 6.43)):
            with self.subTest(index=index):
                magnitudes = np.sin(2 * np.pi * signal_frequency * self.times)
                with patch("luyten.uncertainty._fit", wraps=_fit) as fitted:
                    frequency = _refine_local(
                        grid, index, edges, self.times, magnitudes, self.sigma
                    )
                self.assertEqual(frequency, grid[index])
                evaluated = [call.args[0] for call in fitted.call_args_list]
                self.assertGreaterEqual(min(evaluated), grid[edges[0]])
                self.assertLessEqual(max(evaluated), grid[edges[1]])

    def test_bad_inputs_are_rejected_by_both_searches(self):
        for overrides, message in (
            ({"times": self.times[:, None]}, "one-dimensional"),
            ({"times": self.times[:-1]}, "matching lengths"),
            ({"magnitudes": np.full(len(self.times), np.inf)}, "finite"),
            ({"sigma": np.zeros(len(self.times))}, "positive"),
            ({"groups": [None] * len(self.times)}, "labels"),
            ({"frequencies": [0, 1]}, "frequency grid"),
            ({"frequencies": [1, np.inf]}, "frequency grid"),
            ({"frequencies": [2, 1]}, "frequency grid"),
            ({"magnitudes": np.full(len(self.times), 14.)}, "variance"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(
                ValueError, message
            ):
                self.analyze(**overrides)
            inputs = {
                "times": self.times, "magnitudes": self.magnitudes,
                "sigma": self.sigma, "groups": self.groups,
                "frequencies": self.frequencies, "offsets": False,
            }
            inputs.update(overrides)
            with self.subTest(message=message), self.assertRaisesRegex(
                ValueError, message
            ):
                search_period(**inputs)

    def test_degrees_of_freedom_and_degenerate_projection(self):
        with self.assertRaisesRegex(ValueError, "at least two simulations"):
            self.analyze(n_sim=1)
        with self.assertRaisesRegex(ValueError, "Insufficient degrees"):
            self.analyze(
                times=self.times[:4], magnitudes=self.magnitudes[:4],
                sigma=self.sigma[:4], groups=self.groups[:4],
            )
        with self.assertRaisesRegex(ValueError, "Omitting set.*insufficient"):
            self.analyze(groups=np.r_[1, np.repeat(2, len(self.times) - 1)])
        with self.assertRaisesRegex(ValueError, "Degenerate.*projection"):
            self.analyze(times=np.zeros(len(self.times)))
        with self.assertRaisesRegex(ValueError, "Degenerate weighted design"):
            search_period(
                np.zeros(len(self.times)), self.magnitudes, self.sigma,
                self.groups, self.frequencies, offsets=False,
            )
