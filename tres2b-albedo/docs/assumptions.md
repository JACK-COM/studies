# Assumptions

Each entry names a choice the result depends on, where it came from, and what we expect would change if it were wrong. Where we followed a published method, the entry says so; where we departed from it, the entry says why. The results these choices produce are in [results.md](results.md).

## The data

- **Kepler long cadence only.** Thirty-minute exposures from 15 quarters. Quarters 8, 12 and 16 are missing because the star fell on a failed detector module once a year. The one-minute data were used only in a systematics test (script `06`).
- **Simple aperture photometry with cotrending basis vectors.** The adopted fit corrects the raw aperture flux with the first eight single-scale cotrending basis vectors under a Gaussian prior of strength α = 10⁻⁴, as Morris, Heng and Kitzmann (2024) describe, using lightkurve's `CBVCorrector`. The pipeline's own corrected flux (PDCSAP) gives a dayside 1 to 3 ppm higher; [results.md](results.md) shows both. Interpolating the basis vectors onto the light-curve timestamps, lightkurve's default, shifts individual quarters by up to 103 ppm rms, so the correction itself carries uncertainty the fit does not propagate.
- **Quality mask.** lightkurve's `hard` mask, which, like its default, removes the cadences flagged for reaction-wheel desaturation. Those recur every few days, close to the 2.47-day orbit; script `06` keeps them and tests dropping the data after each one.
- **Published infrared eclipse depths, as published.** Four Spitzer depths from the abstract of O'Donovan et al. (2010) and one ground-based Ks depth, 0.062 ± 0.012%, from the abstract of Croll et al. (2010). We did not re-reduce any infrared data.
- **No variability between epochs.** The Kepler, Spitzer and ground-based observations were taken in different years. We assume the planet's dayside did not change. Morris and colleagues found no significant year-to-year albedo variation for this planet.

## The light-curve model

- **Circular orbit.** Barclay et al. (2012) find the eccentricity consistent with zero.
- **The phase curve is a cosine.** Planet brightness varies as the cosine of orbital phase between a nightside and a dayside level, with no phase offset and no higher harmonics. Beaming is a sine and ellipsoidal variation a cosine at twice the orbital frequency. A bright spot shifted from the substellar point would bias the dayside slightly; Morris and colleagues prefer a homogeneous reflector for this planet.
- **Geometry is fitted, not fixed.** Morris and colleagues fix the period, transit time, stellar mass, impact parameter and stellar temperature to literature values. We fit the period, transit time, planet-to-star radius ratio, impact parameter and scaled semi-major axis with broad priors, which lets the geometry absorb some of the noise model's influence (impact parameter and scaled semi-major axis shift by about 3σ between noise models on PDCSAP flux).
- **Exposure time.** Each 29.4-minute Kepler exposure is modelled as the mean of seven evenly spaced instants including both ends, which smears the transit slightly more than a true 29.4-minute average. The effect is on the transit's ingress and egress shape; correcting it means rerunning the four fits.
- **Limb darkening.** Quadratic, with Gaussian priors centred on LDTk's predictions for the star and widened to σ = 0.05, much wider than LDTk's own error. The fits pull away from those centres by about 3.5σ; [results.md](results.md) lists this as unexplained.
- **The planet is a uniform disk** during eclipse, which ignores the brightness pattern across the planet's face.

## The noise model

- **Gaussian process noise.** Correlated stellar and instrumental noise is a Matérn-3/2 Gaussian process, plus white jitter and a free offset per quarter, as Morris and colleagues use.
- **Our reading of the published amplitude prior.** Morris and colleagues put a Gaussian prior on the process amplitude centred on a quantity σ_f, which their paper does not define. We read σ_f as the standard deviation of the out-of-transit flux (62 ppm on the adopted flux). The fitted amplitude lands at 223 ppm, 26 prior widths from that centre, which suggests our reading differs from theirs. The adopted dayside barely changes when the second noise term is added and the prior stops binding, so this choice moves the amplitude more than the dayside.
- **Timescale.** Fixed at 30 days in the single-term fits, as published. The adopted fit frees it (uniform between 5 and 60 days) and adds a second, damped-oscillator term with quality factor 1/√2, because the residual power spectrum on PDCSAP flux showed excess power between 1 and 20 days that a single 30-day term could not shape.

## From dayside brightness to albedo

- **The glow is a blackbody.** The planet's Kepler-band thermal emission is that of a single-temperature blackbody fitted to the five infrared depths. A real atmosphere departs from a blackbody, most of all at visible wavelengths where molecular and atomic absorption bands sit; the atmosphere-model grid below exists to show how much.
- **The star is a PHOENIX model spectrum** at the star's effective temperature (5875 K, SWEET-Cat), interpolated by petitRADTRANS. Earlier scripts (`03` to `07`) used a blackbody star.
- **Band responses.** Kepler, TESS and Spitzer use their published response curves. The Ks band is a flat top-hat from 1.98 to 2.36 µm because we did not fetch the instrument's filter curve.
- **The reported albedo error is statistical only.** It propagates the dayside's uncertainty, not the spread between flux products (0.026 against 0.041), the uncertainty in the dayside temperature, or the choice of atmosphere model. Those are each larger than the statistical error on their own, and are reported separately in [results.md](results.md) rather than combined.

## The atmosphere models

- **Cloud-free.** No condensates. Hot Jupiters as hot as this one may still hold silicate or other clouds, which would raise the albedo; none of our models can produce that.
- **Equilibrium chemistry at solar metallicity**, carbon-to-oxygen ratio 0.55, from petitRADTRANS's precomputed tables.
- **Temperature profile.** The analytic Guillot (2010) dayside profile as petitRADTRANS implements it, gridded over the equilibrium temperature T_eq (1200 to 2200 K) and nine values of the visible-to-infrared opacity ratio, with infrared opacity 0.01 cm² g⁻¹ and internal temperature 200 K. petitRADTRANS sets the irradiation temperature to √2 T_eq. The best fits sit at T_eq 1400 to 1425 K, an irradiation temperature of 1980 to 2015 K, close to the 2025 K the star's temperature and the orbit give. Priors are flat over the grid points; the opacity-ratio values are unevenly spaced (0.1 to 4), so the prior is not flat in that ratio.
- **Continuum opacity in the blue.** The hydrogen collision-induced absorption tables start at 0.5 and 0.6 µm, and the models run from 0.34 µm. How petitRADTRANS treats wavelengths outside those tables has not been checked; Rayleigh scattering and H⁻ dominate the blue continuum, so the effect is probably small.
- **Three opacity variants:** sodium and potassium with two published treatments of their far line wings (Allard and Burrows), and the Allard variant with titanium and vanadium oxides added. The variants are a way to bracket plausible visible-light absorbers, not a survey of what the planet's atmosphere could hold.
- **Evidence depends on the grid.** The Bayesian evidence is the mean likelihood over the grid, so it depends on the grid's extent. Evidence differences compare the three variants on a common grid and mean nothing in absolute terms.

## Stellar and planetary parameters

Stellar effective temperature, surface gravity, metallicity, radius and mass come from SWEET-Cat (Sousa et al. 2021). Its quoted temperature error (13 K) is spectroscopic only and probably optimistic. The planet's mass, 1.17 ± 0.04 Jupiter masses, comes from radial velocities as quoted by Faigler and Mazeh (2015), and sets the surface gravity used in the atmosphere models.
