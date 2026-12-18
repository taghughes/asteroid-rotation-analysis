"""Common photometric corrections and input checks."""

import numpy as np

CORRECTED_JD = "Light-time corrected JD Horizons"
PHASE_ANGLE = "Phase angle deg Horizons"
HG_MAGNITUDE = "HG distance and phase corrected magnitude"


def require_numeric_columns(frame, columns):
    """Require a nonempty table with finite values in the listed columns."""
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")
    if frame.empty:
        raise ValueError("The input CSV has no observations.")
    try:
        values = frame[list(columns)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Required columns must be numeric.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Required columns must contain finite values.")


def distance_correction(heliocentric_au, observer_au):
    """Return the magnitude correction for both distances in AU."""
    return 5 * np.log10(heliocentric_au * observer_au)


def hg_dimming(phase_deg, slope):
    """Return the H,G phase dimming in magnitudes for angles in degrees."""
    if not np.isfinite(slope):
        raise ValueError("The H,G slope must be finite.")
    phase_deg = np.asarray(phase_deg, dtype=float)
    if not np.isfinite(phase_deg).all() or np.any(
        (phase_deg < 0) | (phase_deg > 180)
    ):
        raise ValueError("Phase angles must be finite and between 0 and 180.")
    tangent = np.tan(np.deg2rad(phase_deg) / 2)
    phi_1 = np.exp(-3.33 * tangent**0.63)
    phi_2 = np.exp(-1.87 * tangent**1.22)
    flux = (1 - slope) * phi_1 + slope * phi_2
    if not np.isfinite(flux).all() or np.any(flux <= 0):
        raise ValueError("The H,G phase function must be finite and positive.")
    return -2.5 * np.log10(flux)


def add_hg_columns(frame, slope):
    """Recompute the H,G columns in place from unaligned photometry."""
    dimming = hg_dimming(frame[PHASE_ANGLE].to_numpy(float), slope)
    frame["HG slope G assumed"] = slope
    frame["HG phase dimming mag"] = dimming
    frame[HG_MAGNITUDE] = frame["Reduced adjusted magnitude"] - dimming


def prepare_photometry(frame, slope, error_floor):
    """Validate the Horizons photometry and add phase and fitting columns."""
    required = (
        "Set", "Julian Date", CORRECTED_JD, "Calibrated adjusted",
        "Reduced adjusted magnitude", PHASE_ANGLE, "Adjusted formal error",
    )
    require_numeric_columns(frame, required)
    if "QC status" in frame and not frame["QC status"].eq("Retained").all():
        raise ValueError("Use the retained-observations CSV.")
    formal_error = frame["Adjusted formal error"].to_numpy(float)
    if np.any(formal_error < 0):
        raise ValueError("Formal errors must be nonnegative.")
    if not np.isfinite(error_floor) or error_floor <= 0:
        raise ValueError("The fitting error floor must be positive.")
    recomputed = [
        column for column in frame
        if column.startswith("HG ") or column == "Fitting sigma mag"
    ]
    frame = frame.drop(columns=recomputed)
    add_hg_columns(frame, slope)
    frame["Fitting sigma mag"] = np.hypot(formal_error, error_floor)
    return frame
