"""Use published infrared eclipse depths to pin T_day, then convert our Kepler dayside to Ag.

IR depths (planet/star flux ratio):
  Spitzer IRAC  O'Donovan et al. 2010, arXiv:0909.3073 abstract: 0.127±0.021, 0.230±0.024,
                0.199±0.054, 0.359±0.060 % at 3.6, 4.5, 5.8, 8.0 um
  CFHT Ks       Croll et al. 2010, arXiv:1005.3027: 0.062 ± 0.012 % (abstract)
Ours: Kepler 7.03±2.32 ppm (03), TESS 31.7±32.7 ppm (04).

Simplifications that bite: star and planet both as blackbodies (real stellar spectra carry
molecular bands in the IR; planet spectra are not Planck), band responses as top-hats or
triangles. Brightness temperatures are therefore approximate to tens of K.
"""
import sys
import numpy as np
from scipy.optimize import brentq

ROOT = sys.argv[1]
k = np.load(f"{ROOT}/out/fit.npz"); rp, ars = float(k["rp"]), float(k["ars"])
Ts = 5850.0          # Barclay et al. 2012 Table 1 lists 5850±50 (attributed to Sozzetti et al.)
h, c, kB = 6.626e-34, 2.998e8, 1.381e-23

def B(lam, T): return 1.0 / (lam ** 5 * (np.exp(h * c / (lam * kB * T)) - 1))
def band_ratio(T, lo, hi, resp=None):
    lam = np.linspace(lo, hi, 400) * 1e-6
    w = lam if resp is None else lam * resp(lam)      # photon-counting weight
    return rp ** 2 * np.trapezoid(w * B(lam, T), lam) / np.trapezoid(w * B(lam, Ts), lam)

IR = [  # name, lo, hi [um], depth, err  (fractions)
    ("Ks 2.15", 1.99, 2.31, 0.062e-2, 0.012e-2),
    ("IRAC 3.6", 3.18, 3.94, 0.127e-2, 0.021e-2),
    ("IRAC 4.5", 4.00, 5.02, 0.230e-2, 0.024e-2),
    ("IRAC 5.8", 5.00, 6.40, 0.199e-2, 0.054e-2),
    ("IRAC 8.0", 6.40, 9.30, 0.359e-2, 0.060e-2),
]
print("Brightness temperature per band (depth = thermal only; reflection negligible here)")
for n, lo, hi, d, e in IR:
    Tb = brentq(lambda T: band_ratio(T, lo, hi) - d, 300, 4000)
    Tlo = brentq(lambda T: band_ratio(T, lo, hi) - (d - e), 300, 4000)
    Thi = brentq(lambda T: band_ratio(T, lo, hi) - (d + e), 300, 4000)
    print(f"  {n:9s} depth {d * 1e6:6.0f}±{e * 1e6:4.0f} ppm  T_b = {Tb:5.0f}  (+{Thi - Tb:.0f}/-{Tb - Tlo:.0f}) K")
print("  (Croll et al. quote Ks T_b = 1636 ± 88 K: compare row 1 as a check on this code)")

# single-temperature blackbody fit to all IR points
Tg = np.arange(1000, 2500, 1.0)
chi = np.array([sum(((band_ratio(T, lo, hi) - d) / e) ** 2 for _, lo, hi, d, e in IR) for T in Tg])
i = chi.argmin(); Tbest = Tg[i]
ok = Tg[chi < chi[i] + 1]
print(f"\nIR blackbody fit: T_day = {Tbest:.0f} K (1-sigma {ok.min():.0f}-{ok.max():.0f}), chi2 = {chi[i]:.1f} for {len(IR) - 1} dof")

# propagate to Kepler
kep = lambda T: band_ratio(T, 0.42, 0.90, lambda l: np.interp(l, [0.42e-6, 0.60e-6, 0.90e-6], [0.1, 1.0, 0.2]))
rpa2 = (rp / ars) ** 2
KEP, KERR = 7.03e-6, 2.32e-6
print("\nKepler band, given that T_day:")
for T in [ok.min(), Tbest, ok.max()]:
    th = kep(T)
    print(f"  T={T:.0f} K  thermal {th * 1e6:5.2f} ppm  => Ag = {(KEP - th) / rpa2:.4f} ± {KERR / rpa2:.4f}")
# Monte Carlo over T_day posterior (from chi2) and Kepler error
rng = np.random.default_rng(1)
p = np.exp(-0.5 * (chi - chi.min())); p /= p.sum()
Ts_draw = rng.choice(Tg, 20000, p=p)
ag = (rng.normal(KEP, KERR, 20000) - np.array([kep(T) for T in Ts_draw[:2000]]).repeat(10)) / rpa2
q = np.percentile(ag, [2.5, 16, 50, 84, 97.5])
print(f"\nAg posterior: median {q[2]:.4f}, 68% [{q[1]:.4f}, {q[3]:.4f}], 95% [{q[0]:.4f}, {q[4]:.4f}]")
print(f"P(Ag < 0.01) = {(ag < 0.01).mean():.2f}")
