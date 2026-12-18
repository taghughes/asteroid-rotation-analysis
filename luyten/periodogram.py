"""Weighted generalized Lomb–Scargle search with floating baselines."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

HOURS_PER_DAY = 24
ROTATION_PERIOD_FACTOR = 2 * HOURS_PER_DAY


@dataclass
class PeriodFit:
    """Grid power, fitted coefficients, and phase-folded observations."""

    power: np.ndarray
    phase: np.ndarray
    aligned: np.ndarray
    summary: dict
    intercepts: np.ndarray


def validate_search_inputs(
    times, magnitudes, sigma, groups, frequencies, *, offsets=False
):
    """Normalize the inputs shared by both weighted period searches."""
    times = np.asarray(times, dtype=float)
    magnitudes = np.asarray(magnitudes, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    groups = np.asarray(groups)
    frequencies = np.asarray(frequencies, dtype=float)
    observation_arrays = (times, magnitudes, sigma, groups)
    if any(values.ndim != 1 for values in observation_arrays):
        raise ValueError("Observation arrays must be one-dimensional.")
    if any(len(values) != len(times) for values in observation_arrays):
        raise ValueError("Observation arrays must have matching lengths.")
    if not all(np.isfinite(values).all() for values in (times, magnitudes)):
        raise ValueError("Observation times and magnitudes must be finite.")
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Fitting sigmas must be finite and positive.")
    if pd.isna(groups).any():
        raise ValueError("Observing-set labels must be present.")
    if (
        frequencies.ndim != 1
        or len(frequencies) < 2
        or not np.isfinite(frequencies).all()
        or np.any(frequencies <= 0)
        or np.any(np.diff(frequencies) <= 0)
    ):
        raise ValueError("Use a strictly increasing, positive frequency grid.")
    baselines = len(pd.unique(groups)) if offsets else 1
    if len(times) <= baselines + 3:
        raise ValueError("Insufficient degrees of freedom for the period fit.")
    return times, magnitudes, sigma, groups, frequencies


def validate_baseline_variance(null_chi2, weighted_magnitudes):
    """Reject zero scatter about the baseline, including roundoff residuals."""
    tolerance = np.finfo(float).eps * len(weighted_magnitudes)
    roundoff = tolerance * np.linalg.norm(weighted_magnitudes)
    if not np.isfinite(null_chi2) or np.sqrt(null_chi2) <= roundoff:
        raise ValueError("Baseline variance must be finite and nonzero.")


def sinusoidal_design(times, frequency, baselines):
    """Append sine and cosine columns to the baseline design matrix."""
    angle = 2 * np.pi * frequency * times
    return np.column_stack((baselines, np.sin(angle), np.cos(angle)))


def refine_peak(frequencies, index, objective, *, maximize=False):
    """Refine within neighboring grid points and compare both endpoints."""
    lower = frequencies[max(0, index - 1)]
    upper = frequencies[min(len(frequencies) - 1, index + 1)]

    def loss(frequency):
        value = objective(frequency)
        return -value if maximize else value

    optimum = minimize_scalar(
        loss, bounds=(lower, upper), method="bounded", options={"xatol": 1e-12}
    )
    return min([frequencies[index], lower, upper, optimum.x], key=loss)


def search_period(times, magnitudes, sigma, groups, frequencies, offsets):
    """Fit either a shared intercept or one intercept per observing set."""
    times, magnitudes, sigma, groups, frequencies = validate_search_inputs(
        times, magnitudes, sigma, groups, frequencies, offsets=offsets
    )
    if offsets:
        baselines = pd.get_dummies(groups).to_numpy(dtype=float)
    else:
        baselines = np.ones((len(times), 1))
    weights = 1 / sigma
    weighted_magnitudes = magnitudes * weights

    def fit(design):
        coefficients, _, rank, _ = np.linalg.lstsq(
            design * weights[:, None], weighted_magnitudes, rcond=None
        )
        if rank < design.shape[1]:
            raise ValueError("Degenerate weighted design in period fit.")
        residuals = (magnitudes - design @ coefficients) * weights
        return coefficients, np.sum(residuals**2)

    _, null_chi2 = fit(baselines)
    validate_baseline_variance(null_chi2, weighted_magnitudes)

    def power_at(frequency):
        design = sinusoidal_design(times, frequency, baselines)
        return 1 - fit(design)[1] / null_chi2

    power = np.array([power_at(frequency) for frequency in frequencies])
    index = np.argmax(power)
    frequency = refine_peak(frequencies, index, power_at, maximize=True)
    design = sinusoidal_design(times, frequency, baselines)
    coefficients, chi2 = fit(design)
    predicted = design @ coefficients
    intercepts = coefficients[:-2]
    baseline_mean = np.mean(intercepts)
    sine, cosine = coefficients[-2:]
    aligned = magnitudes - baselines @ intercepts + baseline_mean
    phase = (times * frequency / 2) % 1
    summary = {
        "offsets": offsets,
        "frequency_cpd": frequency,
        "photometric_period_h": HOURS_PER_DAY / frequency,
        "candidate_rotation_h": ROTATION_PERIOD_FACTOR / frequency,
        "peak_power": power_at(frequency),
        "amplitude_mag": 2 * np.hypot(sine, cosine),
        "rmse_mag": np.sqrt(np.mean((magnitudes - predicted) ** 2)),
        "chi2": chi2,
        "pearson_raw": np.corrcoef(magnitudes, predicted)[0, 1],
        "baseline_mean": baseline_mean,
        "sin_coefficient": sine,
        "cos_coefficient": cosine,
    }
    return PeriodFit(power, phase, aligned, summary, intercepts)
