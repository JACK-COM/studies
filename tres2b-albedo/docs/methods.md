# Methods

The analysis runs as eleven numbered scripts in `code/`. Scripts `01` to `07` are a first pass with simpler tools (least squares, blackbodies, approximate band shapes); scripts `08` to `10` redo the measurement to the standard of the current literature and supersede the first pass where they overlap. Each script's docstring states its method and sources in more detail. What each choice assumes is in [assumptions.md](assumptions.md).

## First pass: is there a signal, and how big?

**`01_fetch_fold.py`** downloads the Kepler long-cadence light curve from the Mikulski Archive for Space Telescopes, removes slow trends with transits and eclipses masked, and folds the data on the orbital period. The secondary eclipse must be masked during detrending, or the trend filter fits it away along with the phase curve.

**`02_phase_fit.py`** fits the transit shape for the planet's size and orbit, then solves one linear least-squares system for the phase curve terms (nightside, day-night contrast, beaming, ellipsoidal) together with a quadratic baseline per data chunk. It then injects known phase-curve amplitudes and checks the fit returns them, which confirms the code: a linear fit recovers its own shapes exactly by construction ([results.md](results.md)).

**`03_robust_albedo.py`** refits with different chunk lengths and reports the spread, which bounds how much the baseline choice moves the dayside (6.8 to 7.8 ppm). It also maps how much of the dayside could be heat as a function of dayside temperature.

**`04_tess.py`** measures the eclipse in ten TESS sectors with a local baseline per eclipse. The error bar comes from running the same estimator at phases where there is no eclipse, which captures correlated noise the formal error misses.

**`05_ir_albedo.py`** converts the published infrared eclipse depths into a dayside temperature, treating planet and star as blackbodies, and from that temperature estimates the thermal part of the Kepler signal.

**`06_beaming_systematics.py`** asks why our first-pass beaming amplitude disagreed with Barclay et al. (2012). It repeats the fit on raw versus pipeline flux, on each of the four observing seasons separately (the star moves between detector modules each quarter), on one-minute versus thirty-minute data, and with data after reaction-wheel desaturations removed. Across flux product and cadence each amplitude moves by 1 to 2 ppm, and across single seasons by more; our beaming and ellipsoidal amplitudes differ from Barclay and colleagues' by about 1 ppm.

**`07_prt_dayside.py`** replaces the blackbody planet with petitRADTRANS atmosphere models over a grid of temperature profiles. Script `10` supersedes it.

## Standard method: a joint Bayesian fit

**`08_ldtk.py`** computes limb-darkening coefficients and their uncertainties for the star in the Kepler and TESS bands with LDTk, which samples PHOENIX stellar atmosphere models.

**`09_gp_nuts.py`** fits the whole Kepler light curve at once, following Morris, Heng and Kitzmann (2024): transit, secondary eclipse, phase curve, beaming and ellipsoidal terms, with correlated noise modelled as a Gaussian process and sampled with the No-U-Turn Sampler. It uses jaxoplanet for the transit, tinygp's quasiseparable kernels for a Gaussian process that scales linearly with the number of points (about 50,000 here), and numpyro for sampling. Flags select the flux product (`--sap`), free the noise timescale (`--rho-free`) and add a second noise term (`--gp2`).

The posterior is badly scaled as first written: parameters differ in curvature by many orders of magnitude (the size before the fix was not logged; after it, the Hessian at the starting point spans about twelve), and the sampler used its maximum trajectory length on every step without diverging, the signature of a poorly matched metric rather than a hard geometry. Three changes fixed it. The script first finds the posterior's peak with L-BFGS, then uses the inverse of the Hessian matrix there as the sampler's starting metric, and samples the transit time and period as scaled offsets from their reference values. Leapfrog steps per iteration fell from 1023 to 31 or 63. The `--hess`, `--diag` and `--psd` flags print the curvature by parameter, run a short sampling test, and compare the residual power spectrum against simulated noise at the same timestamps.

**`10_dayside_bands.py`** takes `09`'s dayside posterior and does three things. It computes brightness temperatures from the infrared depths with a PHOENIX stellar spectrum and the real Spitzer band responses. It fits each of three petitRADTRANS atmosphere variants over a grid of temperature profiles (equilibrium temperature and visible-to-infrared opacity ratio) to all six eclipse depths, reporting each variant's albedo, Kepler-band heat and evidence. And it finds where the best model of each variant disagrees with the others across 0.35 to 5 µm.

## Shared modules

- **`common.py`**: stellar and planetary constants with their sources, the published infrared depths, the instrument response curves, band integration and the PHOENIX stellar spectrum.
- **`dayside_model.py`**: the petitRADTRANS forward model (thermal and reflected light) shared by `07` and `10`.
- **`prt_defaults.py`**: pins petitRADTRANS's default opacity files so a run never stops at an interactive prompt.
- **`00_fetch_bands.py`**: downloads the instrument response curves.
