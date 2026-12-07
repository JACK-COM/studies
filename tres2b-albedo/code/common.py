"""Shared constants, band responses and band integration for every TrES-2b script.

Every number carries its source. Scripts 08 onward import named items with code/ on sys.path; some
constants (errors, K_RV, MSTAR_MSUN) are recorded for reference and not used by any script.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BANDS = ROOT / "data" / "bands"
(ROOT / "out").mkdir(exist_ok=True)

# ---- system (sources inline) ----
P_ORB = 2.47061344                 # d; Kepler ephemeris used since 01
TEFF, E_TEFF = 5875.0, 13.0        # SWEET-Cat, Sousa et al. 2021 (HARPS-N); error is spectroscopic-only and optimistic
LOGG, E_LOGG = 4.45, 0.02          # SWEET-Cat
FEH, E_FEH = 0.01, 0.01            # SWEET-Cat; inflate to ~0.05 for LD priors
RSTAR_RSUN, MSTAR_MSUN = 1.015, 0.999   # SWEET-Cat Radius_t / Mass_t (catalog mass error 0.004 Msun is implausibly small)
MP_RV_MJUP = 1.17                  # Faigler & Mazeh 2015, Mp,RV 1.17 ± 0.04
K_RV = 181.3                       # m/s, spectroscopic, as quoted by Barclay et al. 2012
RSUN_CM, MJUP_G, G_CGS = 6.957e10, 1.898e30, 6.674e-8
EXPTIME_LC = 1765.5 / 86400        # Kepler long-cadence integration, d

# ---- published infrared eclipse depths (ppm) ----
IR_DEPTHS = [  # name, band key, depth, err, source
    ("Ks", "ks", 620.0, 120.0, "Croll et al. 2010, arXiv:1005.3027 abstract (0.062 ± 0.012 %)"),
    ("IRAC3.6", "irac1", 1270.0, 210.0, "O'Donovan et al. 2010, arXiv:0909.3073 abstract"),
    ("IRAC4.5", "irac2", 2300.0, 240.0, "O'Donovan et al. 2010"),
    ("IRAC5.8", "irac3", 1990.0, 540.0, "O'Donovan et al. 2010"),
    ("IRAC8.0", "irac4", 3590.0, 600.0, "O'Donovan et al. 2010"),
]

# ---- instrument responses: real curves, photon-counting (electrons per photon) ----
def _load(name, scale):
    """Two-column response table; '#' comments and non-numeric header rows are skipped."""
    path = BANDS / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run code/00_fetch_bands.py first")
    rows = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"): continue
        parts = s.replace(",", " ").split()
        try: rows.append((float(parts[0]) * scale, float(parts[1])))
        except (ValueError, IndexError): continue
    a = np.array(rows)
    if not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError(f"{name}: wavelengths not strictly increasing; np.interp would be silently wrong")
    return a[:, 0], np.clip(a[:, 1], 0, None)

_CURVES = {
    "kepler": _load("kepler_response_hires1.txt", 1e-3),        # nm -> um; Van Cleve 2009, Kepler Instrument Handbook
    "tess": _load("tess-response-function-v2.0.csv", 1e-3),     # nm -> um; Vanderspek 2020, v2.0
    "irac1": _load("080924ch1trans_full.txt", 1.0),              # um; IRSA IRAC spectral response, electrons/photon
    "irac2": _load("080924ch2trans_full.txt", 1.0),
    "irac3": _load("080924ch3trans_full.txt", 1.0),
    "irac4": _load("080924ch4trans_full.txt", 1.0),
}
# CFHT WIRCam Ks: no curve fetched; top-hat over 1.98-2.36 um (approximate, flagged)
_CURVES["ks"] = (np.array([1.979, 1.98, 2.36, 2.361]), np.array([0.0, 1.0, 1.0, 0.0]))

def response(band, lam_um):
    w, r = _CURVES[band]
    return np.interp(lam_um, w, r, left=0.0, right=0.0)

def band_ratio(lam_um, f_planet, f_star, band, rp_rs):
    """Eclipse depth in ppm for surface fluxes F_lambda (same units) on grid lam_um.
    Photon-counting detectors weight by lambda * response."""
    wgt = response(band, lam_um) * lam_um
    return rp_rs ** 2 * np.trapezoid(wgt * f_planet, lam_um) / np.trapezoid(wgt * f_star, lam_um) * 1e6

def planck_lam(lam_um, T):
    """Blackbody F_lambda = pi * B_lambda, cgs per cm, on lam in um."""
    lam = lam_um * 1e-4; h, c, k = 6.626e-27, 2.998e10, 1.381e-16
    return np.pi * 2 * h * c ** 2 / lam ** 5 / np.expm1(h * c / (lam * k * T))

_STAR = None
def phoenix_flam(lam_um, teff=TEFF):
    """PHOENIX stellar surface F_lambda (erg/s/cm2/cm) via petitRADTRANS.
    pRT returns (array[:, (wavelength cm, F_nu per Hz)], radius); F_lambda = F_nu c / lambda^2."""
    global _STAR
    if _STAR is None or _STAR[0] != teff:
        from petitRADTRANS.stellar_spectra.phoenix import phoenix_star_table
        a = phoenix_star_table.compute_spectrum(teff)[0]
        _STAR = (teff, a[:, 0] * 1e4, a[:, 1] * 2.998e10 / a[:, 0] ** 2)
    return np.interp(lam_um, _STAR[1], _STAR[2])

def kepler_fits():
    """Transit geometry from 02 (least-squares). Superseded by 09's posterior once it exists."""
    with np.load(ROOT / "out" / "fit.npz") as k:
        return float(k["rp"]), float(k["ars"]), float(k["inc"]), float(k["T0"])
