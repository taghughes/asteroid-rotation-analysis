# Asteroid Rotation Analysis

A reproducible scientific computing pipeline for estimating the rotational period of main-belt asteroid (1964) Luyten from astronomical photometry.

Implemented in Python, the pipeline integrates NASA/JPL Horizons ephemerides, weighted generalized Lomb-Scargle periodograms, numerical optimization, and Monte-Carlo uncertainty estimates.

**Candidate rotational period: 4.9017 ± 0.0036 hours (local statistical uncertainty)**

## Results

The [final report](paper/rotation_analysis_paper.pdf) analyzes 39 calibrated Skynet observations of (1964) Luyten spanning 13 days. The strongest brightness signal repeats every **2.45085 hours**. Assuming two brightness cycles per rotation gives a candidate rotation period of **4.9017 ± 0.0036 hours**. The ±13.07 seconds measures local precision at the selected peak. In 364 of 2,000 residual-scaled simulations (18.2%), the full search selected a peak outside that region. This fraction describes simulated data conditional on the fitted model.

![Phase-folded light curve at 4.9017 hours with four observing sets and a fitted double-peaked curve](figures/phase_fold_no_offsets.png)

The phase-fold error bars show the formal photometric errors. Fitting adds a 0.10 mag term in quadrature to account for additional scatter. The notebook’s default periodogram zooms to 4–6 hours within the 2–96 hour rotation search. The [full-range periodogram](figures/periodogram_no_offsets_full_range.png) marks the competing 95.53 hour solution.

## My Contributions

This project was conducted by Thomas A.G. Hughes and Yanrui Wu as part of undergraduate coursework at Duke University.

My contributions include the research methodology, mathematical and statistical framework, photometry, photometric calibration and rotational period analysis. I also developed the reproducible Python anaylsis pipeline, numerical fitting and uncertainty estimations, visualizations, and automated tests contained in this repository.

The additional authors credited in the accompanying report contributed to the development and operation of the Skynet Robotic Telescope Network, in accordance with its authorship policy.

## Model and sampling sensitivity

| Model | Candidate hours | RMSE (mag) | χ² |
| --- | ---: | ---: | ---: |
| Shared intercept (report) | 4.901697 | 0.1907 | 125.26 |
| Four set intercepts | 4.905071 | 0.1366 | 62.25 |

The two models shift the candidate period by 12.15 seconds, close to the quoted local uncertainty. Each model normalizes its periodogram using its own baseline-only fit. The reported estimate uses the shared intercept. Omitting set 1 shifts the global optimum to 4.7382 hours. Omitting set 3 shifts it to 95.5117 hours. With sparse coverage and mixed filters, both observing times and residual differences between sets can affect which alias the fit selects.

The code implements a weighted generalized Lomb–Scargle fit with a shared or per-set baseline, bounded numerical peak refinement, and batched Gaussian simulations. The [notebook](notebooks/rotation_analysis.ipynb) documents the equations and reports profile intervals, a ranked alias table, and leave-one-set-out diagnostics. The report compares the result with DAMIT’s 4.89997-hour estimate. [DAMIT asteroid entry](https://damit.cuni.cz/projects/damit/asteroids/view/11319)

## Run the analysis

The notebook was verified with Python 3.14.6. Create a virtual environment from the repository root.

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the pinned dependencies and open JupyterLab.

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Run all cells in [rotation_analysis.ipynb](notebooks/rotation_analysis.ipynb). The kernel can start in the repository root or in `notebooks/`. Local Jupyter is the supported path. Opening the notebook alone in Colab omits the sibling data and Python package. The default uses archived ephemerides and runs offline after dependency installation.

To refresh geometry, install `astroquery==0.4.12`, set `REFRESH_HORIZONS = True`, and rerun with internet access. NASA/JPL may update its underlying orbit solution. The refresh writes to `results/horizons/`. [JPL Horizons manual](https://ssd.jpl.nasa.gov/horizons/manual.html)

Run checks from the repository root with `python -m pip check` and `python -m unittest discover -s tests -v`. See [figure export instructions](figures/README.md) to refresh the two README previews.

## Data, credits, and reuse

The archive starts with 39 calibrated measurements retained from 52 images, with 9, 8, 10, and 12 measurements in the four observing sets. Sections 2 and 3 of the [final report](paper/rotation_analysis_paper.pdf) describe observations and calibration. The archive cannot regenerate raw image processing, individual rejection decisions, or reference-star calibration. The [data dictionary](data/README.md) describes the input fields, the ephemeris archive, and the generated outputs.

The observations and photometry use the [Skynet Robotic Telescope Network and Afterglow](https://docs.skynetgo.org/observe/tools/afterglow/). Reference-star calibration uses the [Pan-STARRS1 catalog](https://doi.org/10.3847/1538-4365/abb82d), and geometry comes from [NASA/JPL Horizons](https://ssd.jpl.nasa.gov/horizons/). The scientific report is Hughes, T. A. G., Wu, Y., et al. (2026), *Independent Photometric Determination of the Rotational Period of the Main-Belt Asteroid (1964) Luyten*. The repository notebook is the maintained reproduction of the period analysis.

## License

The [MIT license](LICENSE) applies to the repository software, including the analysis notebook code, and its software documentation. 

The research report, observational data, and derived scientific figures are excluded from the MIT License. These materials remain subject to their respective ownership, attribution, and data-provider requirements.