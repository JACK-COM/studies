# References

Papers are listed by first author and year as the other documents cite them, with arXiv identifiers. The study used the arXiv versions.

## Measurements of TrES-2b

- Barclay, T., et al. 2012, *Photometrically derived masses and radii of the planet and star in the TrES-2 system*. [arXiv:1210.4592](https://arxiv.org/abs/1210.4592). Kepler eclipse depth 6.5 +1.7/−1.8 ppm, beaming and ellipsoidal amplitudes.
- Croll, B., et al. 2010, *Near-infrared thermal emission from the hot Jupiter TrES-2b: ground-based detection of the secondary eclipse*. [arXiv:1005.3027](https://arxiv.org/abs/1005.3027). Ks-band eclipse depth and brightness temperature.
- Esteves, L. J., De Mooij, E. J. W., and Jayawardhana, R. 2013, *Optical phase curves of Kepler exoplanets*. [arXiv:1305.3271](https://arxiv.org/abs/1305.3271). Kepler eclipse depth 7.5 ± 1.7 ppm.
- Faigler, S., and Mazeh, T. 2015, *BEER analysis of Kepler and CoRoT light curves II*. [arXiv:1407.2361](https://arxiv.org/abs/1407.2361). Radial-velocity planet mass used here.
- Kipping, D. M., and Spiegel, D. S. 2011, *Detection of visible light from the darkest world*. [arXiv:1108.2297](https://arxiv.org/abs/1108.2297). First detection of the planet's visible light; geometric albedo 0.0253 ± 0.0072 if all reflected, below 0.01 with thermal emission modelled.
- Morris, B. M., Heng, K., and Kitzmann, D. 2024, *Observations of scattered light from exoplanet atmospheres*. [arXiv:2401.13635](https://arxiv.org/abs/2401.13635). The joint-fit method `09` follows; geometric albedo 0.01, dayside temperature 1653 K.
- O'Donovan, F. T., et al. 2010 (arXiv posting 2009), *Detection of planetary emission from the exoplanet TrES-2 using Spitzer/IRAC*. [arXiv:0909.3073](https://arxiv.org/abs/0909.3073). Four infrared eclipse depths.
- Ranjan, S., et al. 2014, *Atmospheric characterization of 5 hot Jupiters with Wide Field Camera 3 on the Hubble Space Telescope*. [arXiv:1403.1266](https://arxiv.org/abs/1403.1266). The one HST transit spectrum of this planet.
- Spiegel, D. S., and Burrows, A. 2010, *Atmosphere and spectral models of the Kepler-field planets HAT-P-7b and TrES-2*. [arXiv:1006.1660](https://arxiv.org/abs/1006.1660).

## Methods and stellar parameters

- Foreman-Mackey, D., et al. 2017, *Fast and scalable Gaussian process modeling with applications to astronomical time series*. [arXiv:1703.09710](https://arxiv.org/abs/1703.09710). The damped-oscillator noise term.
- Guillot, T. 2010, *On the radiative equilibrium of irradiated planetary atmospheres*. [arXiv:1006.4702](https://arxiv.org/abs/1006.4702). The temperature profile used in the atmosphere models.
- Kipping, D. M. 2013, *Efficient, uninformative sampling of limb darkening coefficients for two-parameter laws*. [arXiv:1308.0009](https://arxiv.org/abs/1308.0009).
- Parviainen, H., and Aigrain, S. 2015, *LDTk: Limb Darkening Toolkit*. [arXiv:1508.02634](https://arxiv.org/abs/1508.02634).
- Sousa, S. G., et al. 2021, *SWEET-Cat 2.0: The Cat just got SWEETer*. [arXiv:2109.04781](https://arxiv.org/abs/2109.04781). Stellar parameters.

## Data

- Kepler and TESS light curves: Mikulski Archive for Space Telescopes (MAST), retrieved with lightkurve.
- Kepler instrument response: Van Cleve, J. 2009, Kepler Instrument Handbook, via the [Kepler science website](https://keplergo.github.io/KeplerScienceWebsite/data/kepler_response_hires1.txt).
- TESS instrument response: Vanderspek, R. 2020, version 2.0, via [HEASARC](https://heasarc.gsfc.nasa.gov/docs/tess/data/tess-response-function-v2.0.csv).
- Spitzer IRAC spectral response: [IRSA calibration files](https://irsa.ipac.caltech.edu/data/SPITZER/docs/irac/calibrationfiles/spectralresponse/).

## Software

The exact versions are in `requirements.lock`. The analysis depends most on lightkurve (data access and cotrending), batman (first-pass transit model), jaxoplanet (transit model in the joint fit), tinygp (Gaussian processes), numpyro (sampling), arviz (convergence diagnostics), LDTk (limb darkening) and petitRADTRANS (atmosphere models and the PHOENIX stellar spectrum).
