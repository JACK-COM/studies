# TrES-2b: how dark is the planet?

TrES-2b (also Kepler-1b) is a hot Jupiter that orbits a Sun-like star every 2.47 days. Kipping and Spiegel (2011) detected its visible light in Kepler data and called it the darkest exoplanet then known: if every photon of its dayside signal were reflected starlight, it would reflect 2.5%, and their models put the true geometric albedo below 1% once the planet's own heat is subtracted. This study set out to re-measure that number from public Kepler photometry and published infrared eclipse depths, using a current standard method.

## Result

The planet's dayside adds 7.8 ± 2.1 parts per million to the system's light in the Kepler band. Part of that is heat: the infrared eclipses imply a dayside near 1690 K, warm enough to glow faintly at visible wavelengths. After subtracting a blackbody estimate of that glow, the geometric albedo is **0.026 ± 0.010**. Both published estimates that remove the glow are lower: Kipping and Spiegel (2011) put it below 0.01, and Morris, Heng and Kitzmann (2024) found 0.01 (+0.00/−0.01). Our value sits about 1.6 of our standard errors above Morris and colleagues. Our day-night contrast, 7.5 ppm, agrees with Kipping and Spiegel's 6.5 ± 1.9 ppm; their atmosphere models assign more of that signal to heat. Morris and colleagues infer a dayside temperature (1653 K) close to ours, but fit 2.21 ppm of reflected light, where ours leaves 5.5 ppm once the glow is removed.

The choice between Kepler's two standard flux products moved the dayside by 1 to 3 ppm, as much as or more than published Kepler values for this planet differ from one another (6.5 to 7.5 ppm); the choice of noise model moved it by 0.1 ppm on the adopted flux product and 1.7 ppm on the other. The study did not set out to test the flux product's effect; it emerged from comparing the four fits, so it is an observation from one planet's data and would need testing on others.

The split between reflected light and glow depends on what the atmosphere is made of. Three cloud-free atmosphere models, fitted to all six eclipse depths, fit about as well as one another, yet give geometric albedos from 0.006 to 0.045 and put between 1.3 and 4.9 ppm of the Kepler-band signal down to heat. They differ most, relative to the signal, in blue-green light (0.45 to 0.55 µm), where an eclipse measurement would tell all three apart; near 1.25 µm only one of them stands apart.

## How far to trust it

The authors are not astronomers. The study did not record a hypothesis or prediction before the analysis. The analysis follows published methods, compares its main results with published values, and records every assumption in [docs/assumptions.md](docs/assumptions.md). Several fitted quantities disagree with physical expectations in ways we have not explained; [docs/results.md](docs/results.md) lists them. Treat the numbers here as a careful replication with open questions, not as a new measurement that supersedes the literature.

## Documents

- [docs/results.md](docs/results.md): every number, the four Kepler fits side by side, comparisons with published values, and the unexplained tensions.
- [docs/assumptions.md](docs/assumptions.md): each choice the result depends on, and what would change if it were wrong.
- [docs/methods.md](docs/methods.md): what each script does and why.
- [docs/reproduce.md](docs/reproduce.md): environment, data, run order and run times.
- [docs/references.md](docs/references.md): papers, data archives and software.

## Contents

- `code/`: the analysis, scripts `00` to `10` run in order, plus shared modules.
- `results/`: posterior samples, model summaries, figures and run logs from the published run.
- `requirements.lock`: the exact Python environment.
