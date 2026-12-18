"""Tests for the photometric corrections, geometry, and weighted fit."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from astropy.table import Table

from luyten.geometry import (
    FORMAL_ERROR_SCREEN_MAG,
    apply_geometry,
    load_observations,
    match_ephemerides,
)
from luyten.periodogram import search_period
from luyten.photometry import (
    CORRECTED_JD,
    HG_MAGNITUDE,
    PHASE_ANGLE,
    distance_correction,
    hg_dimming,
    prepare_photometry,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class PhotometryTests(unittest.TestCase):
    def setUp(self):
        self.photometry = pd.DataFrame({
            "Set": [1, 2],
            "Julian Date": [2461360.1, 2461361.2],
            CORRECTED_JD: [2461360.0, 2461361.1],
            "Calibrated adjusted": [15.0, 16.0],
            "Reduced adjusted magnitude": [14.0, 14.5],
            PHASE_ANGLE: [0.0, 4.0],
            "Adjusted formal error": [0.03, 0.04],
        })

    def test_zero_phase_has_zero_dimming(self):
        self.assertEqual(hg_dimming(0.0, 0.15), 0.0)

    def test_invalid_hg_inputs_are_rejected(self):
        for phase, slope, message in (
            (0.0, np.nan, "slope"),
            (np.nan, 0.15, "Phase angles"),
            (180.0, 0.15, "phase function"),
        ):
            with self.subTest(phase=phase, slope=slope):
                with self.assertRaisesRegex(ValueError, message):
                    hg_dimming(phase, slope)

    def test_unit_distances_have_zero_correction(self):
        self.assertEqual(distance_correction(1.0, 1.0), 0.0)

    def test_missing_column_is_rejected(self):
        frame = self.photometry.drop(columns=PHASE_ANGLE)
        with self.assertRaisesRegex(ValueError, "Missing required CSV"):
            prepare_photometry(frame, 0.15, 0.10)

    def test_invalid_formal_error_is_rejected(self):
        for invalid in (-0.01, np.inf, np.nan):
            with self.subTest(invalid=invalid):
                self.photometry.loc[0, "Adjusted formal error"] = invalid
                with self.assertRaises(ValueError):
                    prepare_photometry(self.photometry, 0.15, 0.10)

    def test_floor_is_added_in_quadrature(self):
        frame = prepare_photometry(self.photometry, 0.15, 0.10)
        np.testing.assert_allclose(
            frame["Fitting sigma mag"], np.hypot([0.03, 0.04], 0.10)
        )


class PeriodSearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.times = np.sort(rng.uniform(0, 9, 90))
        self.groups = np.repeat([1, 2, 3], 30)
        self.sigma = np.linspace(0.09, 0.12, len(self.times))
        self.frequencies = np.linspace(2, 16, 2001)
        self.frequency = 9.78123
        self.signal = 0.22 * np.sin(2 * np.pi * self.frequency * self.times)

    def test_recovers_injected_period_and_amplitude(self):
        fit = search_period(
            self.times, 14.0 + self.signal, self.sigma, self.groups,
            self.frequencies, offsets=False,
        )
        self.assertAlmostEqual(fit.summary["frequency_cpd"], self.frequency, 6)
        self.assertAlmostEqual(fit.summary["amplitude_mag"], 0.44, 7)
        self.assertAlmostEqual(
            fit.summary["candidate_rotation_h"], 48 / self.frequency, 6
        )

    def test_recovers_injected_period_with_set_offsets(self):
        intercepts = np.array([13.1, 14.2, 15.3])
        fit = search_period(
            self.times, intercepts[self.groups - 1] + self.signal, self.sigma,
            self.groups, self.frequencies, offsets=True,
        )
        self.assertAlmostEqual(fit.summary["frequency_cpd"], self.frequency, 6)
        np.testing.assert_allclose(fit.intercepts, intercepts, atol=1e-7)


class HorizonsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = DATA_DIR / "calibrated_photometry.csv"
        cls.observations = load_observations(path)
        cls.ephemerides = Table.read(
            DATA_DIR / "horizons_ephemerides.ecsv", format="ascii.ecsv"
        )
        cls.julian_dates = cls.observations["Julian Date"].to_numpy(float)

    def test_matches_reordered_ephemerides(self):
        geometry = match_ephemerides(self.julian_dates, self.ephemerides[::-1])
        np.testing.assert_allclose(
            geometry["Horizons returned JD UTC"], self.julian_dates,
            rtol=0, atol=0.01 / 86400,
        )
        phase_by_jd = dict(zip(self.ephemerides["datetime_jd"],
                               self.ephemerides["alpha_true"]))
        expected_phase = [
            phase_by_jd[jd] for jd in geometry["Horizons returned JD UTC"]
        ]
        np.testing.assert_array_equal(geometry[PHASE_ANGLE], expected_phase)

    def test_rejects_wrong_target(self):
        ephemerides = self.ephemerides.copy()
        ephemerides["targetname"] = "11319 1995 UJ6"
        with self.assertRaisesRegex(ValueError, "Unexpected Horizons target"):
            match_ephemerides(self.julian_dates, ephemerides)

    def test_rejects_mismatched_epochs(self):
        ephemerides = self.ephemerides.copy()
        ephemerides["datetime_jd"][0] += 1 / 86400
        with self.assertRaisesRegex(ValueError, "within 0.01 s"):
            match_ephemerides(self.julian_dates, ephemerides)

    def test_archive_matches_query_payload(self):
        path = DATA_DIR / "horizons_query.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        payload = metadata["payload"]
        self.assertEqual(metadata["target"], ["1964 Luyten (2007 P-L)"])
        self.assertEqual(set(self.ephemerides["targetname"]),
                         set(metadata["target"]))
        self.assertEqual(payload["COMMAND"].strip("\"'"), "1964;")
        self.assertEqual(payload["CENTER"].strip("'"), "500@399")
        self.assertEqual(payload["QUANTITIES"].strip("'"), "19,20,21,24,43")
        epochs = np.array(payload["TLIST"].splitlines(), dtype=float)
        np.testing.assert_allclose(
            epochs, np.sort(self.julian_dates), rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            epochs, np.sort(self.ephemerides["datetime_jd"]),
            rtol=0, atol=0.01 / 86400,
        )

    def test_archive_passes_the_paper_screening_criterion(self):
        counts = self.observations.groupby("Set").size().to_dict()
        self.assertEqual(counts, {1: 9, 2: 8, 3: 10, 4: 12})
        self.assertTrue(self.observations["QC status"].eq("Retained").all())
        errors = self.observations["Adjusted formal error"]
        self.assertTrue(errors.ge(0).all() and errors.lt(0.075).all())
        self.assertEqual(FORMAL_ERROR_SCREEN_MAG, 0.075)

    def test_reception_jds_must_be_unique_and_pass_error_screen(self):
        for column, value, message in (
            ("Julian Date", self.julian_dates[1], "unique reception"),
            ("Adjusted formal error", 0.075, "Retained formal errors"),
        ):
            with self.subTest(column=column), TemporaryDirectory() as temp:
                observations = self.observations.copy()
                observations.loc[0, column] = value
                path = Path(temp) / "observations.csv"
                observations.to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, message):
                    load_observations(path)

    def test_geometry_preserves_calibration(self):
        geometry = match_ephemerides(self.julian_dates, self.ephemerides)
        processed, audit = apply_geometry(self.observations, geometry, 0.15)
        for column in ("Calibrated adjusted", "Adjusted formal error"):
            pd.testing.assert_series_equal(
                processed[column], self.observations[column]
            )
        self.assertEqual(len(audit), 39)

    def test_cached_geometry_recovers_paper_period(self):
        geometry = match_ephemerides(self.julian_dates, self.ephemerides)
        processed, _ = apply_geometry(self.observations, geometry, 0.15)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "horizons_photometry.csv"
            processed.to_csv(path, index=False, float_format="%.10f")
            frame = prepare_photometry(pd.read_csv(path), 0.15, 0.10)
        corrected_jd = frame[CORRECTED_JD].to_numpy(float)
        fit = search_period(
            corrected_jd - corrected_jd.min(),
            frame[HG_MAGNITUDE].to_numpy(float),
            frame["Fitting sigma mag"].to_numpy(float),
            frame["Set"].to_numpy(),
            np.linspace(0.5, 24.0, 32001),
            offsets=False,
        )
        period = fit.summary["candidate_rotation_h"]
        self.assertAlmostEqual(period, 4.901697, 6)
        self.assertAlmostEqual(fit.summary["peak_power"], 0.604497, 6)
