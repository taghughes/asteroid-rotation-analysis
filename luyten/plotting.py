"""Lightcurve, periodogram, and uncertainty plots for the notebook."""

import matplotlib.pyplot as plt
import numpy as np

from .periodogram import HOURS_PER_DAY, ROTATION_PERIOD_FACTOR
from .photometry import HG_MAGNITUDE


def _save_figure(fig, path, show):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _scatter_sets(ax, x, y, errors, groups):
    for group in np.unique(groups):
        mask = groups == group
        ax.errorbar(
            x[mask], y[mask], yerr=errors[mask], fmt="o", ms=4,
            capsize=2, label=f"Set {group}",
        )
    ax.invert_yaxis()
    ax.grid(alpha=0.2)
    ax.legend()


def plot_chronological(frame, slope, output, show):
    """Plot apparent, distance-corrected, and H,G-corrected magnitudes."""
    julian_dates = frame["Julian Date"].to_numpy()
    reference_jd = julian_dates.min()
    errors = frame["Adjusted formal error"].to_numpy()
    groups = frame["Set"].to_numpy()
    curves = (
        ("apparent_lightcurve", "Calibrated adjusted",
         "Calibrated apparent magnitude"),
        ("distance_corrected_lightcurve", "Reduced adjusted magnitude",
         "Distance-corrected magnitude"),
        ("hg_corrected_lightcurve", HG_MAGNITUDE,
         "Distance and phase-corrected magnitude"),
    )
    for name, column, label in curves:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        _scatter_sets(
            ax, julian_dates - reference_jd, frame[column].to_numpy(),
            errors, groups,
        )
        title = f"(1964) Luyten — {label}"
        if column == HG_MAGNITUDE:
            title += f" (G = {slope:.2f})"
        ax.set(xlabel=f"JD − {reference_jd:.6f} (days)", ylabel=label,
               title=title)
        _save_figure(fig, output / f"{name}.png", show)


def plot_periodogram(fit, frequencies, path, *, rotation_domain,
                     rotation_axis, show, alias_period_h=None):
    """Plot grid power with an optional zoom specified in rotational hours."""
    factor = ROTATION_PERIOD_FACTOR if rotation_axis else HOURS_PER_DAY
    periods = factor / frequencies
    best_period = factor / fit.summary["frequency_cpd"]
    axis_label = "Candidate rotational" if rotation_axis else "Photometric"
    label = "with set offsets" if fit.summary["offsets"] else "no set offsets"
    title = f"(1964) Luyten — H,G corrected ({label})"
    if rotation_domain is None:
        limits = (periods.min(), periods.max())
    else:
        limits = tuple(
            hour * factor / ROTATION_PERIOD_FACTOR for hour in rotation_domain
        )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(periods, fit.power, lw=1)
    ax.axvline(best_period, ls="--", label=f"Best period: {best_period:.4f} h")
    if alias_period_h is not None:
        alias = alias_period_h * factor / ROTATION_PERIOD_FACTOR
        ax.axvline(alias, ls=":", color="tab:purple",
                   label=f"Leading alias: {alias:.2f} h")
    ax.set(xlabel=f"{axis_label} period (hours)",
           ylabel="Normalized Lomb–Scargle power", title=title, xlim=limits)
    ax.grid(alpha=0.2)
    ax.legend()
    _save_figure(fig, path, show)


def plot_period_fit(
    fit, frequencies, errors, groups, output, *, domain, rotation_axis, show
):
    """Plot one periodogram and its corresponding rotational phase fold."""
    summary = fit.summary
    offsets = summary["offsets"]
    tag = "with_offsets" if offsets else "no_offsets"
    label = "with set offsets" if offsets else "no set offsets"
    title = f"(1964) Luyten — H,G corrected ({label})"

    plot_periodogram(
        fit, frequencies, output / f"periodogram_{tag}.png",
        rotation_domain=domain, rotation_axis=rotation_axis, show=show,
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))
    _scatter_sets(ax, fit.phase, fit.aligned, errors, groups)
    phase = np.linspace(0, 1, 600)
    model = (
        summary["baseline_mean"]
        + summary["sin_coefficient"] * np.sin(4 * np.pi * phase)
        + summary["cos_coefficient"] * np.cos(4 * np.pi * phase)
    )
    ax.plot(phase, model, label="Fitted double-peaked signal")
    rotation = summary["candidate_rotation_h"]
    magnitude_label = "Set-aligned " if offsets else ""
    ax.set(xlim=(0, 1), title=title,
           xlabel=f"Rotational phase (trial period {rotation:.4f} h)",
           ylabel=magnitude_label + "H,G corrected magnitude")
    ax.legend()
    _save_figure(fig, output / f"phase_fold_{tag}.png", show)


def plot_uncertainty(result, frequencies, output, show):
    """Plot the local profile, local simulations, and full-search aliases."""
    diagnostics = result.tables["fit_diagnostics"].iloc[0]
    best = diagnostics["best_period_h"]
    intervals = result.tables["period_uncertainty_summary"]
    scaled = intervals[intervals["method"].eq(
        "local profile: residual-scaled sigma"
    )].set_index("level")["delta_chi2"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(result.profile_periods, result.profile_delta_chi2,
            label="Profile Δχ²")
    ax.axvline(best, ls="--", label=f"{best:.6f} h")
    ax.axhline(1, ls=":", label="68% fixed σ")
    ax.axhline(scaled.loc[68.27], ls="-.", label="68% scaled σ")
    ax.axhline(scaled.loc[95.0], ls="--", alpha=0.65, label="95% scaled σ")
    ax.set(xlabel="Candidate rotational period (h)", ylabel="Δχ²",
           title="(1964) Luyten — local period uncertainty")
    ax.legend()
    ax.grid(alpha=0.2)
    _save_figure(fig, output / "local_profile.png", show)

    trials = result.tables["monte_carlo_trials"].groupby(
        "noise_model", sort=False
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for name, group in trials:
        ax.hist((group["local_period_h"] - best) * 3600, bins=45,
                histtype="step", linewidth=1.5, label=name)
    ax.axvline(0, ls="--")
    ax.set(xlabel="Local fitted period − original period (seconds)",
           ylabel="Simulations", title="Parametric Monte Carlo — local peak")
    ax.legend()
    ax.grid(alpha=0.2)
    _save_figure(fig, output / "local_monte_carlo.png", show)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(frequencies[0], frequencies[-1], 471)
    for name, group in trials:
        ax.hist(ROTATION_PERIOD_FACTOR / group["global_period_h"], bins=bins,
                histtype="step", linewidth=1.4, label=name)
    ax.axvline(HOURS_PER_DAY / diagnostics["photometric_period_h"],
               ls="--", label="Original peak")
    ax.set(xlabel="Photometric frequency (cycles/day)", ylabel="Simulations",
           title="Full-search Monte Carlo — alias sensitivity", yscale="log")
    ax.legend()
    ax.grid(alpha=0.2)
    _save_figure(fig, output / "global_aliases.png", show)
