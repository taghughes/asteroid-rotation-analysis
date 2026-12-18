"""Load retained observations and match JPL Horizons observer ephemerides."""

from datetime import datetime, timezone

import astropy.units as u
import numpy as np
import pandas as pd

from .photometry import (
    CORRECTED_JD,
    HG_MAGNITUDE,
    PHASE_ANGLE,
    add_hg_columns,
    distance_correction,
    hg_dimming,
    require_numeric_columns,
)

HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
HORIZONS_CENTER = "500@399"
HORIZONS_TARGET = "1964"
HORIZONS_QUANTITIES = "19,20,21,24,43"
EXPECTED_RETAINED_OBSERVATIONS = 39
FORMAL_ERROR_SCREEN_MAG = 0.075
SECONDS_PER_DAY = 86400
MINUTES_PER_DAY = 1440
LIGHT_SECONDS_PER_AU = 499.004783836

APPROXIMATE_GEOMETRY = (
    "r AU approximate", "Delta AU approximate", "Phase angle deg approximate",
    "Light-time corrected JD approximate",
)


def load_observations(path):
    """Read the 39 unique calibrated, retained observations for this run."""
    frame = pd.read_csv(path)
    required = (
        "Set", "Obs", "Julian Date", "Calibrated adjusted",
        "Adjusted formal error", *APPROXIMATE_GEOMETRY,
        "Distance correction", "Reduced adjusted magnitude",
    )
    require_numeric_columns(frame, required)
    if (
        len(frame) != EXPECTED_RETAINED_OBSERVATIONS
        or "QC status" not in frame
        or not frame["QC status"].eq("Retained").all()
        or frame.duplicated(["Set", "Obs"]).any()
    ):
        raise ValueError("Expected all 39 unique retained observations.")
    if frame["Julian Date"].duplicated().any():
        raise ValueError("Expected unique reception Julian dates.")
    errors = frame["Adjusted formal error"].to_numpy(float)
    if np.any((errors < 0) | (errors >= FORMAL_ERROR_SCREEN_MAG)):
        raise ValueError("Retained formal errors must be in [0, 0.075) mag.")
    return frame


def fetch_ephemerides(julian_dates):
    """Retrieve the original observer quantities and their query metadata."""
    try:
        from astroquery.jplhorizons import Horizons
    except ModuleNotFoundError as exc:
        if exc.name != "astroquery":
            raise
        raise ModuleNotFoundError(
            "Live retrieval requires Astroquery. See the README."
        ) from exc

    query = Horizons(
        id=HORIZONS_TARGET,
        id_type="smallbody",
        location=HORIZONS_CENTER,
        epochs=sorted(set(julian_dates.tolist())),
    )
    options = {
        "quantities": HORIZONS_QUANTITIES,
        "extra_precision": True,
        "optional_settings": {"TIME_DIGITS": "FRACSEC"},
        "cache": False,
    }
    payload = query.ephemerides(get_query_payload=True, **options)
    ephemerides = query.ephemerides(**options)
    metadata = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": HORIZONS_URL,
        "target": sorted(set(map(str, ephemerides["targetname"]))),
        "payload": payload,
    }
    return ephemerides, metadata


def _ephemeris_values(ephemerides, name, unit):
    column = ephemerides[name]
    if np.ma.getmaskarray(column).any():
        raise ValueError(f"Missing Horizons value in {name}.")
    values = np.asarray(column.quantity.to_value(unit), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite Horizons value in {name}.")
    return values


def match_ephemerides(julian_dates, ephemerides):
    """Match each reception JD to one ephemeris row, in observation order."""
    names = set(map(str, ephemerides["targetname"]))
    if not names or not all(
        name.lower().startswith(f"{HORIZONS_TARGET} luyten") for name in names
    ):
        raise ValueError(f"Unexpected Horizons target: {names}")
    if len(ephemerides) != len(np.unique(julian_dates)):
        raise ValueError("Incomplete Horizons ephemeris.")

    returned = _ephemeris_values(ephemerides, "datetime_jd", u.day)
    indices = np.argmin(
        np.abs(julian_dates[:, None] - returned[None, :]), axis=1
    )
    difference_seconds = np.abs(julian_dates - returned[indices])
    if difference_seconds.max() * SECONDS_PER_DAY > 0.01:
        raise ValueError("Horizons epochs must agree within 0.01 s.")
    if len(np.unique(indices)) != len(julian_dates):
        raise ValueError("Expected a one-to-one Horizons epoch match.")

    columns = (
        ("r AU Horizons", "r", u.au),
        ("Delta AU Horizons", "delta", u.au),
        (PHASE_ANGLE, "alpha_true", u.deg),
        ("S-T-O deg Horizons", "alpha", u.deg),
        ("Light time minutes Horizons", "lighttime", u.min),
    )
    geometry = {"Horizons returned JD UTC": returned[indices]}
    for label, name, unit in columns:
        geometry[label] = _ephemeris_values(ephemerides, name, unit)[indices]
    return pd.DataFrame(geometry)


def apply_geometry(observations, geometry, slope):
    """Apply Horizons corrections and compare them with the old geometry."""
    if len(observations) != len(geometry):
        raise ValueError("Observation and geometry row counts differ.")
    observations = observations.reset_index(drop=True)
    geometry = geometry.reset_index(drop=True)
    radius = geometry["r AU Horizons"].to_numpy(float)
    distance = geometry["Delta AU Horizons"].to_numpy(float)
    phase = geometry[PHASE_ANGLE].to_numpy(float)
    light_time = geometry["Light time minutes Horizons"].to_numpy(float)
    values = np.column_stack([radius, distance, phase, light_time])
    if (
        not np.isfinite(values).all()
        or np.any(radius <= 0)
        or np.any(distance <= 0)
        or np.any(light_time <= 0)
        or np.any((phase < 0) | (phase > 180))
    ):
        raise ValueError("Invalid Horizons geometry.")
    range_light_time = distance * LIGHT_SECONDS_PER_AU / 60
    if np.max(np.abs(light_time - range_light_time)) > 0.001:
        raise ValueError("Horizons light time is inconsistent with range.")

    corrected = observations.drop(columns=list(APPROXIMATE_GEOMETRY))
    for column in geometry:
        corrected[column] = geometry[column]
    corrected[CORRECTED_JD] = (
        observations["Julian Date"].to_numpy(float)
        - light_time / MINUTES_PER_DAY
    )
    corrected["Distance correction"] = distance_correction(radius, distance)
    corrected["Reduced adjusted magnitude"] = (
        corrected["Calibrated adjusted"] - corrected["Distance correction"]
    )
    add_hg_columns(corrected, slope)
    corrected["Geometry source"] = (
        "NASA/JPL Horizons; Earth geocenter; quantities " + HORIZONS_QUANTITIES
    )
    corrected["Geometry source URL"] = HORIZONS_URL

    previous_columns = [
        "Set", "Obs", "Julian Date", *APPROXIMATE_GEOMETRY,
        "Distance correction", "Reduced adjusted magnitude",
    ]
    audit = pd.concat([observations[previous_columns], geometry], axis=1)
    audit["New light-time corrected JD"] = corrected[CORRECTED_JD]
    audit["New distance correction"] = corrected["Distance correction"]
    audit["Old HG corrected magnitude"] = (
        observations["Reduced adjusted magnitude"]
        - hg_dimming(observations["Phase angle deg approximate"], slope)
    )
    audit["New HG corrected magnitude"] = corrected[HG_MAGNITUDE]
    audit["Change in corrected magnitude"] = (
        audit["New HG corrected magnitude"]
        - audit["Old HG corrected magnitude"]
    )
    return corrected, audit
