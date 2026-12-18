# Data dictionary

The archive contains 39 calibrated, retained measurements of asteroid (1964) Luyten. The reception dates are treated as UTC. The exposure-midpoint convention remains unverified. The report describes input screening and calibration in sections 2 and 3.

## Retained photometry

[`calibrated_photometry.csv`](calibrated_photometry.csv) supplies the following fields.

| Field | Meaning |
| --- | --- |
| `Set`, `Obs` | Composite key consisting of the observing-set number and the observation identifier within that set. The four sets contain 9, 8, 10, and 12 retained measurements. |
| `Telescope & Filter` | Telescope and filter or passband label, as recorded for the observation. |
| `Julian Date` | Reception Julian date in days, interpreted as UTC. |
| `Calibrated adjusted` | Calibrated apparent asteroid magnitude in mag after the reference-star and filter adjustments. |
| `Adjusted formal error` | Formal photometric uncertainty in mag. |
| `QC status` | `Retained` for every row in this archive. |
| `r AU approximate`, `Delta AU approximate`, `Phase angle deg approximate` | Earlier estimates of heliocentric distance and observer distance in AU, and phase angle in degrees. |
| `Light-time corrected JD approximate` | Earlier light-time-corrected Julian date in days. |
| `Distance correction`, `Reduced adjusted magnitude` | Earlier distance correction and distance-normalized magnitude in mag. Horizons-derived values replace these columns in the processed table. |

The report excludes measurements with formal error **at or above 0.075 mag** during screening, alongside image and contamination checks. The subsequent period fit adds **0.10 mag in quadrature** to each retained formal error as an adopted fitting term. The plot error bars use the formal errors. This retained-only table lacks records for assigning rejection reasons by row.

## Horizons archive

[`horizons_ephemerides.ecsv`](horizons_ephemerides.ecsv) holds the response for (1964) Luyten at Earth’s geocenter (`500@399`). [`horizons_query.json`](horizons_query.json) records the endpoint, exact request, and retrieval timestamp `2026-12-18T00:00:20.226300+00:00`.

| Horizons field | Processed quantity |
| --- | --- |
| `targetname`, `datetime_jd` | The returned identity and UTC reception JD, matched to each observation within 0.01 s. |
| `r`, `delta` | Heliocentric and observer distances in AU for the distance correction. |
| `alpha_true`, `alpha` | True phase angle and S–T–O angle in degrees. `alpha_true` is used for the H,G correction with assumed `G = 0.15`. |
| `lighttime` | One-way light time in minutes. Subtracting it from the reception JD in consistent units gives the Horizons light-time-corrected JD. |

The original approximate geometry feeds the old/new audit. The optional live refresh writes a new ephemeris and query record beneath `results/horizons/`, alongside the processed photometry and audit. The files in `data/` are read-only inputs to the notebook. [JPL Horizons manual](https://ssd.jpl.nasa.gov/horizons/manual.html)

## Generated outputs

`results/` contains corrected photometry and period, slope-sensitivity, and intercept summaries. `results/plots/` contains the light curves, periodograms, and phase folds. `results/period_uncertainty/` contains profile intervals, all 4,000 trials, alias ranks, omission diagnostics, and uncertainty plots. Git ignores the generated `results/` tree.
