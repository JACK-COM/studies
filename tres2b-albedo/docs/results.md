# Results

Every number below comes from a script in `code/` and, where noted, a log or file in `results/`. Uncertainties are one standard deviation unless stated. Depths and amplitudes are in parts per million (ppm) of the system's total light. The assumptions behind each step are in [assumptions.md](assumptions.md); the method is in [methods.md](methods.md).

## How bright is the dayside in Kepler light?

Four joint fits of the full Kepler long-cadence light curve (script `09`) cross two choices: which Kepler flux product goes in, and how the correlated stellar and instrumental noise is modelled. All four converged: rank-normalised r̂ ≤ 1.01, no divergent transitions, two chains of 1000 samples each, and an effective sample size above 700 for every parameter (`results/convergence.txt`). Both chains start from the point the optimiser found, so r̂ checks their agreement after warmup, not convergence from scattered starting points. On the adopted fit that point has one negative Hessian eigenvalue (`09_sap_gp2.log`), so it is a stationary point rather than a confirmed peak. Values in the table are posterior means; script `10` and the albedo use the adopted fit's posterior median dayside, 7.89 ± 2.10 ppm (`10_gp2_sap.log`).

| Flux product | Noise model | Dayside Fd | Nightside Fn | Beaming B | Ellipsoidal E | Log |
|---|---|---|---|---|---|---|
| PDCSAP | one GP term, fixed 30 d timescale | 9.0 ± 2.8 | 3.7 ± 2.8 | 1.95 ± 0.50 | 4.45 ± 0.47 | `09_morris.log` |
| PDCSAP | two GP terms, free timescales | 10.7 ± 2.8 | 4.3 ± 3.4 | 2.29 ± 1.08 | 5.01 ± 0.88 | `09_gp2_rhofree.log` |
| SAP + CBV | one GP term, fixed 30 d timescale | 7.7 ± 2.2 | 0.1 ± 2.2 | 1.59 ± 0.39 | 4.47 ± 0.39 | `09_sap_morris.log` |
| SAP + CBV | two GP terms, free timescales | **7.8 ± 2.1** | 0.3 ± 2.6 | 1.23 ± 0.79 | 4.31 ± 0.41 | `09_sap_gp2.log` |

The adopted fit is the last row. It uses the flux product Morris, Heng and Kitzmann (2024) used (simple aperture photometry corrected with cotrending basis vectors), and on that product the dayside barely moves between noise models. Pipeline-corrected flux (PDCSAP) carries much more correlated noise: its out-of-transit scatter is 168 ppm against 62 ppm, and it raises the dayside by 1 to 3 ppm and the nightside by about 4 ppm.

Earlier Kepler measurements:

| Source | Dayside (ppm) |
|---|---|
| Kipping and Spiegel 2011 | 6.5 ± 1.9 (day-night contrast, Fd − Fn) |
| Barclay et al. 2012 | 6.5 +1.7/−1.8 |
| Esteves et al. 2013 | 7.5 ± 1.7 |
| This study, least squares (script `03`) | 7.0 ± 2.3 |
| This study, adopted (script `09`) | 7.8 ± 2.1 |

Kipping and Spiegel's figure is a day-night contrast, not a dayside; the adopted fit's contrast is 7.8 − 0.3 = 7.5 ppm. The two eclipse depths and the contrast span 6.5 to 7.5 ppm. The least-squares value is from `logs/03_robust_albedo_rerun.log`, where five settings of the drift model give 6.8 to 7.8 ppm.

Ten sectors of TESS photometry (script `04`) give an eclipse depth of 32 ± 33 ppm over 97 eclipses, with the error taken from the same estimator at 20 phases away from the eclipse: no detection, and no constraint on the albedo (`logs/04_tess_rerun.log`).

Two checks test the code rather than the data. Script `02` adds three sets of known phase-curve amplitudes to the real light curve and refits; each comes back exactly (`logs/02_phase_fit_rerun.log`). Script `04` adds a 40 ppm eclipse at six phases and recovers 40.00 ppm each time. Both fits are linear in the injected shapes, so exact recovery is expected by construction: it confirms the code, and the uncertainties alone say whether a signal stands above the noise.

## How hot is the dayside?

Published infrared eclipse depths from Spitzer (O'Donovan et al. 2010) and the Canada-France-Hawaii Telescope (Croll et al. 2010) give brightness temperatures from 1480 to 1820 K across five bands (`10_gp2_sap.log`). A single blackbody fits all five at 1686 K (1638 to 1732 K) with χ² of 4.1 for 4 degrees of freedom. Morris and colleagues infer 1653 (+70/−50) K.

Our Ks-band brightness temperature, 1728 K, is higher than the 1636 ± 88 K Croll and colleagues quote. Replacing our PHOENIX stellar spectrum with a blackbody star lowers ours to 1691 K, because PHOENIX is 8.9% brighter than a blackbody in Ks; the remaining 55 K is within Croll and colleagues' error, but we have not checked which stellar model or planet radius they used. The Ks band response here is approximated as a flat top-hat.

## What is the geometric albedo?

Subtracting a 1686 K blackbody's Kepler-band glow (2.40 ppm) from the adopted dayside from the adopted posterior median dayside (7.89 ppm) leaves 5.49 ppm of reflected light, a geometric albedo of **0.026 ± 0.010**. The same subtraction on the PDCSAP two-term fit gives 0.041. Kipping and Spiegel (2011) put the albedo below 0.01 once thermal emission is modelled; Morris and colleagues find 0.01 (+0.00/−0.01).

Three cloud-free atmosphere models, computed with petitRADTRANS over a grid of temperature profiles and fitted to all six eclipse depths (script `10`), give different splits of the same Kepler signal:

| Atmosphere model | Geometric albedo | Kepler-band heat | ln Z relative to best |
|---|---|---|---|
| Sodium and potassium, Allard line wings | 0.045 [0.040, 0.046] | 1.3 ppm | −0.85 |
| Sodium and potassium, Burrows line wings | 0.022 [0.020, 0.023] | 2.1 ppm | 0 |
| Allard wings plus TiO and VO | 0.006 [0.002, 0.008] | 4.9 ppm | −1.03 |

The evidence differences, 0.85 and 1.03 in ln Z, are small, so the data do not clearly prefer any of these models. Each model's albedo range is narrow; we read that as its chemistry, more than the fit, setting the albedo, which makes the spread between models the real uncertainty.

## Where would a new observation tell the models apart?

The best-fitting spectrum of each model agrees in the infrared, where it was fitted, and diverges at shorter wavelengths (`10_gp2_sap.log`, figure `results/10_spectra_rhofree_gp2_sap.png`):

| Wavelength | Allard | Burrows | Allard + TiO/VO |
|---|---|---|---|
| 0.40 µm | 35 | 35 | 25 |
| 0.77 µm (potassium line) | 7 | 5 | 16 |
| 1.00 µm | 16 | 41 | 24 |
| 1.25 µm | 53 | 116 | 50 |
| 1.60 µm | 160 | 244 | 159 |

Eclipse depths are in ppm, averaged over a resolving power of about 100.

As a fraction of the eclipse depth, the models differ most between 0.45 and 0.55 µm, where their mean depths are 36.0, 12.6 and 4.9 ppm: the one band here that separates all three. At 1.25 µm only the Burrows model stands apart (51.0, 116.8 and 47.1 ppm). Both sets of figures are computed from `results/best_spectra_rhofree_gp2_sap.npz` rather than printed by script `10`.

Whether any current instrument reaches the precision these differences need on a V ≈ 11.4 star is not something this study has checked.

## What does not fit

These are unexplained. Each appears in both flux products, so none comes from the choice of flux product.

- **Limb darkening.** Three of the four fits want u1 ≈ 0.31 and u2 ≈ −0.03, and the PDCSAP two-term fit 0.34 and 0.00; the stellar models in LDTk predict 0.495 ± 0.006 and 0.154 ± 0.004 (script `08`, `results/ldtk.json`). The transit is grazing (impact parameter 0.84), which may leave limb darkening poorly constrained and correlated with geometry. We have not tested that.
- **Ellipsoidal amplitude.** 4.3 to 5.0 ppm in the joint fits, against about 3.2 ppm predicted from the radial-velocity mass of 1.17 Jupiter masses (Faigler and Mazeh 2015). Script `06`'s least-squares fits on long-cadence PDCSAP and SAP flux gave 3.6 and 2.8 ppm, consistent with the prediction, and on short-cadence flux 1.9 ppm; its other variants scatter more widely (`logs/06_beaming_systematics_rerun.log`). The prediction was computed by hand from standard formulas and is not in the code.
- **Beaming amplitude.** 1.2 to 2.3 ppm in the joint fits, against about 2.6 ppm predicted; script `06` gave 2.4 and 2.9 ppm on long-cadence PDCSAP and SAP flux, and 1.7 ppm on short-cadence flux.
- **Noise timescale.** Where the main GP timescale is free, it runs to the edge of its allowed range: the 5 d floor on PDCSAP, 57 of a 60 d ceiling on SAP + CBV. The timescale is free only in the two-term fits, so its effect cannot be separated from the second GP term's: together they move the dayside 0.1 ppm on SAP + CBV and 1.7 ppm on PDCSAP (table above).
- **GP amplitude prior.** Under the prior we took from Morris and colleagues, the GP amplitude lands 26 prior widths from the prior's centre (223 ppm against 62 ± 6 ppm). The most likely cause is our reading of an undefined quantity in that prior ([assumptions.md](assumptions.md)).
