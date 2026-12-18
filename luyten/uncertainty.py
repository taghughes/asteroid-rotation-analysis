"""No-offset profile intervals, parametric simulations, and alias checks."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.signal import find_peaks
from scipy.stats import f as f_distribution

from .periodogram import (
    HOURS_PER_DAY,
    ROTATION_PERIOD_FACTOR,
    refine_peak,
    sinusoidal_design,
    validate_baseline_variance,
    validate_search_inputs,
)


@dataclass
class UncertaintyResult:
    """Output tables and the fitted local chi-squared profile."""

    tables: dict
    profile_periods: np.ndarray
    profile_delta_chi2: np.ndarray


def _fit(frequency, times, magnitudes, sigma):
    design = sinusoidal_design(times, frequency, np.ones(len(times)))
    # Preserve the original profile fit's division by sigma.
    coefficients = np.linalg.lstsq(
        design / sigma[:, None], magnitudes / sigma, rcond=None
    )[0]
    predicted = design @ coefficients
    chi2 = np.sum(((magnitudes - predicted) / sigma) ** 2)
    return chi2, predicted


def _basis(times, sigma, frequencies):
    """Project weighted sine and cosine off the weighted constant."""
    weights = 1 / sigma
    weight_norm = np.linalg.norm(weights)
    if not np.isfinite(weight_norm) or weight_norm == 0:
        raise ValueError("Degenerate weighted constant in projection.")
    tolerance = np.finfo(float).eps * len(times) * weight_norm
    constant = weights / weight_norm
    angles = 2 * np.pi * frequencies[:, None] * times
    sine = np.sin(angles) * weights
    cosine = np.cos(angles) * weights
    sine -= (sine @ constant)[:, None] * constant
    cosine -= (cosine @ constant)[:, None] * constant
    sine_norm = np.linalg.norm(sine, axis=1)
    if not np.isfinite(sine_norm).all() or np.any(sine_norm <= tolerance):
        raise ValueError("Degenerate weighted sine projection.")
    sine /= sine_norm[:, None]
    cosine -= np.sum(cosine * sine, axis=1)[:, None] * sine
    cosine_norm = np.linalg.norm(cosine, axis=1)
    if not np.isfinite(cosine_norm).all() or np.any(cosine_norm <= tolerance):
        raise ValueError("Degenerate weighted cosine projection.")
    cosine /= cosine_norm[:, None]
    return constant, sine, cosine


def _improvement(magnitudes, sigma, sine, cosine):
    weighted = magnitudes / sigma
    return (sine @ weighted) ** 2 + (cosine @ weighted) ** 2


def _refine(frequencies, index, times, magnitudes, sigma):
    def chi2_at(frequency):
        return _fit(frequency, times, magnitudes, sigma)[0]

    return refine_peak(frequencies, index, chi2_at)


def _refine_local(frequencies, index, edges, times, magnitudes, sigma):
    """Keep the optimizer's entire bracket inside the selected basin."""
    left, right = edges
    return _refine(
        frequencies[left:right + 1], index - left, times, magnitudes, sigma
    )


def _candidate_indices(gain):
    """Find distinct interior peaks and one-sided boundary maxima."""
    candidates = find_peaks(gain)[0].tolist()
    # Skip over flat samples at each edge to find the first inward change.
    changes = np.flatnonzero(gain[:-1] != gain[1:])
    if changes.size:
        if gain[0] > gain[changes[0] + 1]:
            candidates.insert(0, 0)
        if gain[-1] > gain[changes[-1]]:
            candidates.append(len(gain) - 1)
    return candidates


def _rank_candidate_peaks(frequencies, gain, times, magnitudes, sigma,
                          null_chi2, chi_min):
    # Brackets for distinct grid maxima can meet at a shared grid point.
    # Key by refined frequency so a shared solution is listed only once.
    refined = {}
    for peak in _candidate_indices(gain):
        frequency = _refine(frequencies, peak, times, magnitudes, sigma)
        if frequency not in refined:
            refined[frequency] = _fit(frequency, times, magnitudes, sigma)[0]
    ranked = sorted(refined.items(), key=lambda candidate: candidate[1])[:15]
    return pd.DataFrame([
        {
            "period_h": ROTATION_PERIOD_FACTOR / frequency,
            "frequency_cpd": frequency,
            "power": 1 - chi2 / null_chi2,
            "delta_chi2": chi2 - chi_min,
            "search_boundary": frequency in (frequencies[0], frequencies[-1]),
        }
        for frequency, chi2 in ranked
    ], columns=["period_h", "frequency_cpd", "power", "delta_chi2",
                "search_boundary"])


def _local_interval(frequencies, index, edges, best_frequency, delta, level):
    """Find the first threshold crossing on either side of the minimum."""
    left, right = edges
    roots = []

    def crossing(frequency):
        return delta(frequency) - level

    sides = ((-1, range(index, left - 1, -1)),
             (1, range(index, right + 1)))
    for direction, indices in sides:
        previous = best_frequency
        root = np.nan
        for index in indices:
            frequency = frequencies[index]
            if direction * (frequency - best_frequency) < 0:
                continue
            if delta(frequency) >= level:
                bounds = sorted([previous, frequency])
                root = brentq(crossing, *bounds, xtol=1e-13)
                break
            previous = frequency
        roots.append(root)
    return (ROTATION_PERIOD_FACTOR / roots[1],
            ROTATION_PERIOD_FACTOR / roots[0])


def _simulate(
    times, sigma, frequencies, basis, predicted, scale, edges, n_sim, seed
):
    sine, cosine = basis
    left, right = edges
    lower = ROTATION_PERIOD_FACTOR / frequencies[right]
    upper = ROTATION_PERIOD_FACTOR / frequencies[left]
    rng = np.random.default_rng(seed)
    rows = []
    noise_models = (("adopted_sigma", 1.0), ("residual_scaled", scale))
    for name, noise_scale in noise_models:
        for start in range(0, n_sim, 100):
            batch_size = min(100, n_sim - start)
            simulated = predicted[:, None] + (
                sigma[:, None] * noise_scale
                * rng.standard_normal((len(times), batch_size))
            )
            weighted = simulated / sigma[:, None]
            scores = (sine @ weighted) ** 2 + (cosine @ weighted) ** 2
            global_indices = np.argmax(scores, axis=0)
            local_indices = left + np.argmax(scores[left:right + 1], axis=0)
            for trial in range(batch_size):
                magnitudes = simulated[:, trial]
                global_f = _refine(
                    frequencies, global_indices[trial], times, magnitudes,
                    sigma,
                )
                local_f = _refine_local(
                    frequencies, local_indices[trial], edges, times,
                    magnitudes, sigma,
                )
                global_period = ROTATION_PERIOD_FACTOR / global_f
                in_basin = lower <= global_period <= upper
                rows.append({
                    "noise_model": name,
                    "trial": start + trial + 1,
                    "global_period_h": global_period,
                    "local_period_h": ROTATION_PERIOD_FACTOR / local_f,
                    "global_in_original_basin": in_basin,
                })
    return pd.DataFrame(rows)


def _leave_one_set_out(times, magnitudes, sigma, groups, frequencies, edges):
    left, right = edges
    lower = ROTATION_PERIOD_FACTOR / frequencies[right]
    upper = ROTATION_PERIOD_FACTOR / frequencies[left]
    rows = []
    for group in np.unique(groups):
        keep = groups != group
        time, mag, err = times[keep], magnitudes[keep], sigma[keep]
        _, sine, cosine = _basis(time, err, frequencies)
        gain = _improvement(mag, err, sine, cosine)
        global_f = _refine(frequencies, np.argmax(gain), time, mag, err)
        local_f = _refine_local(
            frequencies, left + np.argmax(gain[left:right + 1]), edges,
            time, mag, err,
        )
        global_period = ROTATION_PERIOD_FACTOR / global_f
        rows.append({
            "omitted_set": group,
            "n_retained": keep.sum(),
            "global_period_h": global_period,
            "local_period_h": ROTATION_PERIOD_FACTOR / local_f,
            "global_in_original_basin": lower <= global_period <= upper,
        })
    return pd.DataFrame(rows)


def analyze_uncertainty(
    times, magnitudes, sigma, groups, frequencies, *, slope, error_floor,
    n_sim, seed,
):
    """Profile the no-offset solution and simulate both noise assumptions."""
    if n_sim < 2:
        raise ValueError("Use at least two simulations per noise model.")
    times, magnitudes, sigma, groups, frequencies = validate_search_inputs(
        times, magnitudes, sigma, groups, frequencies
    )
    dof = len(magnitudes) - 4  # Baseline, sine, cosine, and frequency.
    for group, count in zip(*np.unique(groups, return_counts=True)):
        if len(magnitudes) - count <= 4:
            raise ValueError(
                f"Omitting set {group} leaves insufficient degrees of freedom."
            )
    constant, sine, cosine = _basis(times, sigma, frequencies)
    weighted = magnitudes / sigma
    null_chi2 = np.sum((weighted - constant * (constant @ weighted)) ** 2)
    validate_baseline_variance(null_chi2, weighted)
    gain = _improvement(magnitudes, sigma, sine, cosine)
    chi_grid = null_chi2 - gain
    index = int(np.argmax(gain))
    best_f = _refine(frequencies, index, times, magnitudes, sigma)
    chi_min, predicted = _fit(best_f, times, magnitudes, sigma)
    best_period = ROTATION_PERIOD_FACTOR / best_f
    scale_squared = chi_min / dof
    scale = np.sqrt(scale_squared)

    maxima = find_peaks(chi_grid)[0]
    left = int(maxima[maxima < index][-1]) if np.any(maxima < index) else 0
    right = (int(maxima[maxima > index][0]) if np.any(maxima > index)
             else len(frequencies) - 1)
    edges = (left, right)
    basin = (ROTATION_PERIOD_FACTOR / frequencies[right],
             ROTATION_PERIOD_FACTOR / frequencies[left])

    def delta_chi2(frequency):
        return _fit(frequency, times, magnitudes, sigma)[0] - chi_min

    intervals = []

    def record(method, level, low, high, **extra):
        intervals.append({
            "method": method,
            "level": level,
            "best_period_h": best_period,
            "lower_h": low,
            "upper_h": high,
            "minus_seconds": (best_period - low) * 3600,
            "plus_seconds": (high - best_period) * 3600,
            **extra,
        })

    for level, fixed in ((68.27, 1.0), (95.0, 3.841459)):
        scaled = scale_squared * f_distribution.ppf(level / 100, 1, dof)
        thresholds = (
            ("adopted sigma fixed", fixed),
            ("residual-scaled sigma", scaled),
        )
        for label, threshold in thresholds:
            low, high = _local_interval(
                frequencies, index, edges, best_f, delta_chi2, threshold
            )
            record(
                f"local profile: {label}", level, low, high,
                delta_chi2=threshold,
            )

    candidate_peaks = _rank_candidate_peaks(
        frequencies, gain, times, magnitudes, sigma, null_chi2, chi_min
    )

    trials = _simulate(
        times, sigma, frequencies, (sine, cosine), predicted, scale, edges,
        n_sim, seed,
    )
    mc_rows = []
    for name, group in trials.groupby("noise_model", sort=False):
        local_period = group["local_period_h"]
        in_basin = group["global_in_original_basin"]
        for level in (68.27, 95.0):
            tail = (100 - level) / 2
            low, high = np.percentile(local_period, [tail, 100 - tail])
            record(f"local parametric MC: {name}", level, low, high)
        mc_rows.append({
            "noise_model": name,
            "trials": len(group),
            "local_std_seconds": local_period.std(ddof=1) * 3600,
            "local_median_h": local_period.median(),
            "global_in_original_basin_fraction": in_basin.mean(),
            "global_outside_count": (~in_basin).sum(),
        })

    diagnostics = {
        "n": len(magnitudes),
        "baseline_days": np.ptp(times),
        "best_period_h": best_period,
        "photometric_period_h": HOURS_PER_DAY / best_f,
        "chi2": chi_min,
        "dof": dof,
        "reduced_chi2": scale_squared,
        "residual_noise_scale": scale,
        "peak_power": 1 - chi_min / null_chi2,
        "basin_lower_h": basin[0],
        "basin_upper_h": basin[1],
        "G": slope,
        "error_floor_mag": error_floor,
        "simulations_per_model": n_sim,
        "seed": seed,
    }
    tables = {
        "candidate_peaks": candidate_peaks,
        "monte_carlo_trials": trials,
        "monte_carlo_summary": pd.DataFrame(mc_rows),
        "leave_one_set_out": _leave_one_set_out(
            times, magnitudes, sigma, groups, frequencies, edges
        ),
        "period_uncertainty_summary": pd.DataFrame(intervals),
        "fit_diagnostics": pd.DataFrame([diagnostics]),
    }
    profile_periods = np.linspace(
        max(basin[0], best_period - 0.025),
        min(basin[1], best_period + 0.025),
        1000,
    )
    profile_delta_chi2 = np.array([
        delta_chi2(ROTATION_PERIOD_FACTOR / period)
        for period in profile_periods
    ])
    return UncertaintyResult(tables, profile_periods, profile_delta_chi2)
