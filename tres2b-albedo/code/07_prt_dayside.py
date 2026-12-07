"""Physical dayside model with petitRADTRANS 3.4: replace the blackbody planet AND star.

Grid over a Guillot dayside temperature profile (equilibrium temperature T_eq; pRT sets T_irr = sqrt(2) T_eq, visible-to-IR
opacity ratio gamma; gamma > 1 gives a thermal inversion), equilibrium chemistry at solar
metallicity and C/O 0.55, with and without TiO/VO. For each model:
  thermal  = emission with scattering off
  total    = emission with scattering on and the star irradiating (adds reflected light)
  reflected = total - thermal; model Ag = reflected Kepler-band depth / (Rp/a)^2
Star: PHOENIX spectrum at 5850 K, removing 05's blackbody-star bias.
Fit: chi2 against IR depths (IRAC x4, Ks) + our Kepler dayside + our TESS eclipse.

Usage: code/07_prt_dayside.py ROOT [--probe]   (--probe: one model, print shapes, exit)
Band responses are approximate (top-hat IR, triangle Kepler, trapezoid TESS).
"""
import sys, warnings, itertools, time
import numpy as np
warnings.filterwarnings("ignore")
from petitRADTRANS.radtrans import Radtrans
from petitRADTRANS import physics
from petitRADTRANS.chemistry.pre_calculated_chemistry import pre_calculated_equilibrium_chemistry_table as chem
from petitRADTRANS.stellar_spectra.phoenix import phoenix_star_table

ROOT = sys.argv[1]; PROBE = "--probe" in sys.argv
k = np.load(f"{ROOT}/out/fit.npz", mmap_mode="r"); rp_rs, ars = float(k["rp"]), float(k["ars"])
RSUN, RJUP, MJUP, G = 6.957e10, 7.1492e9, 1.898e30, 6.674e-8
Rs = 0.95 * RSUN                      # Barclay et al. 2012 Table 1 ("this work")
Rp = rp_rs * Rs
Mp = 1.17 * MJUP                      # RV mass, Faigler & Mazeh 2015 (Mp,RV 1.17 ± 0.04)
g = G * Mp / Rp ** 2
a = ars * Rs
Ts = 5850.0

DATA = [  # name, lo_um, hi_um, kind, depth_ppm, err_ppm
    ("Kepler", 0.42, 0.90, "kep", 7.03, 2.32),
    ("TESS", 0.60, 1.00, "tess", 31.7, 32.7),
    ("Ks", 1.99, 2.31, "hat", 620.0, 120.0),
    ("IRAC3.6", 3.18, 3.94, "hat", 1270.0, 210.0),
    ("IRAC4.5", 4.00, 5.02, "hat", 2300.0, 240.0),
    ("IRAC5.8", 5.00, 6.40, "hat", 1990.0, 540.0),
    ("IRAC8.0", 6.40, 9.30, "hat", 3590.0, 600.0),
]
def resp(kind, lam_um, lo, hi):
    if kind == "kep": return np.interp(lam_um, [0.42, 0.60, 0.90], [0.1, 1.0, 0.2], left=0, right=0)
    if kind == "tess": return np.interp(lam_um, [0.60, 0.65, 0.95, 1.00], [0, 1, 1, 0], left=0, right=0)
    return ((lam_um >= lo) & (lam_um <= hi)).astype(float)

P = np.logspace(-6, 2, 80)
def make(species, scattering):
    return Radtrans(pressures=P, line_species=[n for n, _ in species], rayleigh_species=["H2", "He"],
                    gas_continuum_contributors=["H2--H2", "H2--He", "H-"],
                    wavelength_boundaries=np.array([0.38, 10.0]), line_opacity_mode="c-k",
                    scattering_in_emission=scattering)

# (pRT species name, chemistry key). Named sources avoid pRT's interactive file prompt.
# Na/K wing profiles set how far the alkali lines absorb into the visible: the darkness physics.
MOL = [("H2O__POKAZATEL", "H2O"), ("CO", "CO"), ("CH4__YT34to10.R1000_0.3-50mu", "CH4"), ("CO2", "CO2")]
ALK_ALLARD = [("Na__NewAllard", "Na"), ("K__Allard", "K")]
ALK_BURROWS = [("Na__Burrows", "Na"), ("K__Burrows", "K")]
TIOVO = [("TiO__McKemmish", "TiO"), ("VO__VOMYT", "VO")]
star = phoenix_star_table.compute_spectrum(Ts)
print("PHOENIX return:", type(star), [np.shape(x) for x in star] if isinstance(star, tuple) else np.shape(star))

def spectrum(rt_th, rt_sc, species, T_eq, gamma):
    T = physics.temperature_profile_function_guillot_dayside(P, 0.01, gamma, np.full_like(P, g), 200.0, T_eq)
    mf, mmw, *_ = chem.interpolate_mass_fractions(np.full_like(P, 0.55), np.zeros_like(P), T, P, full=True)
    mass = {name: mf[key] for name, key in species}
    for s in ("H2", "He", "H", "H-", "e-"): mass[s] = mf[s]   # H- continuum needs H and e- too
    common = dict(temperatures=T, mass_fractions=mass, mean_molar_masses=mmw, reference_gravity=g)
    w, f_th, _ = rt_th.calculate_flux(**common)
    _, f_tot, _ = rt_sc.calculate_flux(**common, star_effective_temperature=Ts, star_radius=Rs,
                                       orbit_semi_major_axis=a, irradiation_geometry="dayside_ave")
    return w * 1e4, f_th, f_tot, T                     # cm -> um

def star_on(lam_um):
    # compute_spectrum -> (array[:, (wavelength cm, F_nu erg/s/cm2/Hz)], radius); pRT planet flux is
    # F_lambda erg/s/cm2/cm, so convert: F_lambda = F_nu * c / lambda^2. Mixing the two gave 1e20 ppm depths.
    sw_cm, fnu = star[0][:, 0], star[0][:, 1]
    flam = fnu * 2.998e10 / sw_cm ** 2
    return np.interp(lam_um, sw_cm * 1e4, flam)

def depths(lam, f):
    fs = star_on(lam); out = []
    for name, lo, hi, kind, _, _ in DATA:
        r = resp(kind, lam, lo, hi) * lam                          # photon weighting
        out.append(rp_rs ** 2 * np.trapezoid(r * f, lam) / np.trapezoid(r * fs, lam) * 1e6)
    return np.array(out)

VARIANTS = [("alkali, Allard wings", "alk", MOL + ALK_ALLARD),
            ("alkali, Burrows wings", "bur", MOL + ALK_BURROWS),
            ("alkali Allard + TiO/VO", "tio", MOL + ALK_ALLARD + TIOVO)]
for label, tag, species in VARIANTS:
    t0 = time.time()
    rt_th, rt_sc = make(species, False), make(species, True)
    print(f"\n=== {label}: opacities ready in {time.time() - t0:.0f} s")
    if PROBE:
        lam, fth, ftot, T = spectrum(rt_th, rt_sc, species, 1700.0, 0.4)
        print("lam range um", lam.min(), lam.max(), "flux shapes", fth.shape, ftot.shape, "T range", T.min(), T.max())
        print("thermal depths ppm", np.round(depths(lam, fth), 1))
        print("total   depths ppm", np.round(depths(lam, ftot), 1))
        print("star check: PHOENIX/BB(5850) at 0.6 um, 4.5 um:",
              [round(float(star_on(np.array([l]))[0] / (np.pi * 2 * 6.626e-27 * 2.998e10 ** 2 / ((l * 1e-4) ** 5 * (np.exp(6.626e-27 * 2.998e10 / (l * 1e-4 * 1.381e-16 * Ts)) - 1)))), 3) for l in (0.6, 4.5)])
        continue
    obs = np.array([d[4] for d in DATA]); err = np.array([d[5] for d in DATA])
    rows = []
    for T_eq, gamma in itertools.product(np.arange(1300, 2201, 50), [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]):
        lam, fth, ftot, T = spectrum(rt_th, rt_sc, species, float(T_eq), gamma)
        dt, dtot = depths(lam, fth), depths(lam, ftot)
        chi = float(np.sum(((dtot - obs) / err) ** 2))
        refl = dtot[0] - dt[0]
        rows.append((chi, T_eq, gamma, dtot[0], dt[0], refl, refl / ((rp_rs / ars) ** 2 * 1e6), dtot))
    rows.sort(key=lambda r: r[0])
    print(" chi2   T_eq gamma | Kepler total thermal reflected  Ag   | Ks  3.6  4.5  5.8  8.0")
    for r in rows[:8]:
        print(f" {r[0]:5.1f}  {r[1]:5.0f} {r[2]:4.2f}  | {r[3]:6.2f} {r[4]:6.2f} {r[5]:7.2f}  {r[6]:.4f} | " + " ".join(f"{x:4.0f}" for x in r[7][2:]))
    np.save(f"{ROOT}/out/prt_grid_{tag}.npy", np.array([r[:7] for r in rows]))
