"""Dayside analysis to standard: real band responses, PHOENIX star, grid posteriors, evidence,
and the observation that would discriminate the models.

1. Brightness temperature per IR band (PHOENIX star, real IRAC curves; Ks still a top-hat).
2. pRT grid per chemistry variant (dayside_model.py), likelihood from all eclipse depths,
   flat priors over the grid points (T_eq evenly spaced; the 9 gamma values are not) => posterior
   on model Ag, Kepler thermal/reflected split, and evidence Z = mean likelihood over the grid
   (prior-volume dependent; compare variants only). T_eq is pRT's Guillot equilibrium temperature;
   T_irr = sqrt(2) T_eq. Results are conditional on dayside_model.py's fixed kappa_ir, T_int,
   metallicity and C/O.
3. Best model per variant: eclipse-depth spectrum 0.35-5 um, and where variants differ most.

Kepler dayside: 09's NUTS posterior (Fd) named by `--posterior <tag>`, default `rhofree_gp2_sap`
(from `09 --sap --gp2 --rho-free`). Tags: rho30 | rhofree, then _gp2, then _sap. Without
`--posterior` and with no default posterior on disk, falls back to 7.03 ± 2.32 (03, least squares).
"""
import sys, itertools, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from common import (ROOT, TEFF, RSTAR_RSUN, MP_RV_MJUP, RSUN_CM, MJUP_G, G_CGS, IR_DEPTHS,
                    band_ratio, planck_lam, phoenix_flam, kepler_fits)
from dayside_model import Dayside, VARIANTS

EXPLICIT = "--posterior" in sys.argv
if EXPLICIT and sys.argv.index("--posterior") + 1 >= len(sys.argv):
    sys.exit("--posterior needs a tag, e.g. rhofree_gp2_sap")
POST = sys.argv[sys.argv.index("--posterior") + 1] if EXPLICIT else "rhofree_gp2_sap"
nuts = ROOT / "out" / f"nuts_{POST}.npz"
if nuts.exists():
    with np.load(nuts) as s:
        rp_rs, ars = float(np.median(s["rp"])), float(np.median(s["ars"]))
        KEP, KERR, src = float(np.median(s["Fd"])), float(np.std(s["Fd"])), f"09 NUTS posterior ({POST})"
elif EXPLICIT:
    sys.exit(f"missing {nuts}: run 09 with the matching flags first")
else:
    rp_rs, ars, _, _ = kepler_fits()
    KEP, KERR, src = 7.03, 2.32, "03 least squares"
print(f"geometry Rp/Rs={rp_rs:.4f} a/Rs={ars:.3f}; Kepler dayside {KEP:.2f} ± {KERR:.2f} ppm ({src})")
rpa2 = (rp_rs / ars) ** 2 * 1e6

# ---------- 1. brightness temperatures ----------
lam = np.linspace(0.34, 10.6, 20000)
fs = phoenix_flam(lam)
print("\n1. Brightness temperatures (PHOENIX star, real IRAC curves)")
for name, band, d, e, _ in IR_DEPTHS:
    f = lambda T, target: band_ratio(lam, planck_lam(lam, T), fs, band, rp_rs) - target
    Tb = brentq(f, 300, 4000, args=(d,)); lo = brentq(f, 300, 4000, args=(d - e,)); hi = brentq(f, 300, 4000, args=(d + e,))
    print(f"  {name:8s} {d:6.0f}±{e:4.0f} ppm  Tb = {Tb:5.0f} +{hi - Tb:.0f}/-{Tb - lo:.0f} K")
# Croll et al. 2010 quote Ks Tb = 1636 ± 88 K (abstract; their method not checked). Compare a blackbody star.
_, ks_band, ks_d, _, _ = IR_DEPTHS[0]
fbb = planck_lam(lam, TEFF)
tb_bb = brentq(lambda T: band_ratio(lam, planck_lam(lam, T), fbb, ks_band, rp_rs) - ks_d, 300, 4000)
ks_ratio = band_ratio(lam, fs, fbb, ks_band, 1.0) / 1e6
print(f"  check: Croll et al. 2010 quote Ks Tb = 1636 ± 88 K. With a blackbody star Tb = {tb_bb:.0f} K; "
      f"PHOENIX is {100 * (ks_ratio - 1):+.1f}% vs a blackbody in Ks")
Tg = np.arange(1000, 2500, 2.0)
def chi2_bb(T):
    fp = planck_lam(lam, T)
    return sum(((band_ratio(lam, fp, fs, b, rp_rs) - d) / e) ** 2 for _, b, d, e, _ in IR_DEPTHS)
chi = np.array([chi2_bb(T) for T in Tg])
best = Tg[chi.argmin()]; ok = Tg[chi < chi.min() + 1]
kth = band_ratio(lam, planck_lam(lam, best), fs, "kepler", rp_rs)
print(f"  IR blackbody T_day = {best:.0f} K ({ok.min():.0f}-{ok.max():.0f}), chi2 {chi.min():.1f}/{len(IR_DEPTHS) - 1}; Kepler thermal at T_day {kth:.2f} ppm"
      f" => Ag = {(KEP - kth) / rpa2:.4f} ± {KERR / rpa2:.4f}")

# ---------- 2. pRT grids ----------
Rs = RSTAR_RSUN * RSUN_CM; Rp = rp_rs * Rs
g = G_CGS * MP_RV_MJUP * MJUP_G / Rp ** 2
obs = np.array([KEP] + [d for _, _, d, _, _ in IR_DEPTHS]); err = np.array([KERR] + [e for _, _, _, e, _ in IR_DEPTHS])
bands = ["kepler"] + [b for _, b, _, _, _ in IR_DEPTHS]
GRID = list(itertools.product(np.arange(1200, 2201, 25), [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]))
results, best_spec = {}, {}
print("\n2. Grid posteriors (flat priors over T_eq 1200-2200 K, 9 gamma values; T_irr = sqrt(2) T_eq)")
for tag, (label, species) in VARIANTS.items():
    model = Dayside(species, g, TEFF, Rs, ars * Rs)
    rows = []
    for T_eq, gamma in GRID:
        w, fth, ftot, _ = model(float(T_eq), gamma)
        fsw = phoenix_flam(w)
        dtot = np.array([band_ratio(w, ftot, fsw, b, rp_rs) for b in bands])
        dth = band_ratio(w, fth, fsw, "kepler", rp_rs)
        c2 = float(np.sum(((dtot - obs) / err) ** 2))
        rows.append((c2, T_eq, gamma, dtot[0], dth, (dtot[0] - dth) / rpa2))
        if not best_spec.get(tag) or c2 < best_spec[tag][0]: best_spec[tag] = (c2, T_eq, gamma, w, ftot / fsw * rp_rs ** 2 * 1e6, fth / fsw * rp_rs ** 2 * 1e6)
    a = np.array(rows); L = np.exp(-0.5 * (a[:, 0] - a[:, 0].min())); wts = L / L.sum()
    lnZ = float(logsumexp(-0.5 * a[:, 0]) - np.log(len(a)))
    def q(col):
        o = np.argsort(a[:, col]); c = np.cumsum(wts[o]); v = a[o, col]
        return v[np.searchsorted(c, 0.16)], v[np.searchsorted(c, 0.5)], v[np.searchsorted(c, 0.84)]
    results[tag] = dict(label=label, chi2_min=float(a[:, 0].min()), lnZ=lnZ,
                        Ag=q(5), kep_thermal=q(4), kep_total=q(3), T_eq=q(1))
    r = results[tag]
    print(f"  {label:24s} chi2_min {r['chi2_min']:4.1f}  lnZ {r['lnZ']:7.2f}  Ag {r['Ag'][1]:.4f} [{r['Ag'][0]:.4f}, {r['Ag'][2]:.4f}]"
          f"  Kepler thermal {r['kep_thermal'][1]:.2f} ppm  T_eq {r['T_eq'][1]:.0f} K")
ref = max(r["lnZ"] for r in results.values())
print("  evidence relative to best: " + ", ".join(f"{t} {r['lnZ'] - ref:+.2f}" for t, r in results.items()))
json.dump(results, open(ROOT / "out" / f"dayside_posteriors_{POST}.json", "w"), indent=1, default=float)

# ---------- 3. where the models disagree ----------
print("\n3. Best-model eclipse depth (ppm) at diagnostic wavelengths")
probe = [(0.40, "blue continuum"), (0.589, "Na D"), (0.70, "red continuum"), (0.767, "K"), (1.0, "1 um"), (1.25, "J"), (1.6, "H"), (2.2, "K-band"), (3.6, "IRAC1"), (4.5, "IRAC2")]
print("  " + " " * 18 + "  ".join(f"{VARIANTS[t][0][:14]:>14s}" for t in best_spec))
for lam0, nm in probe:
    vals = []
    for t, (_, _, _, w, tot, _) in best_spec.items():
        m = np.abs(w - lam0) < lam0 / 200                       # R ~ 100 bin
        vals.append(np.mean(tot[m]))
    print(f"  {lam0:4.2f} um {nm:12s}" + "  ".join(f"{v:14.1f}" for v in vals) + f"   spread {max(vals) - min(vals):6.1f}")
np.savez(ROOT / "out" / f"best_spectra_{POST}.npz", **{f"{t}_{k}": v for t, (c2, T, gm, w, tot, th) in best_spec.items() for k, v in (("w", w), ("tot", tot), ("th", th))})

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 5.5))
for t, (c2, T, gm, w, tot, th) in best_spec.items():
    k = np.ones(25) / 25
    ax.plot(w, np.convolve(tot, k, "same"), label=f"{VARIANTS[t][0]} (T_eq {T:.0f} K, γ {gm})")
ax.errorbar([0.64], [KEP], [KERR], fmt="o", c="k", label="Kepler (this work)")
cen = {"ks": 2.15, "irac1": 3.6, "irac2": 4.5, "irac3": 5.8, "irac4": 8.0}
ax.errorbar([cen[b] for _, b, _, _, _ in IR_DEPTHS], [d for _, _, d, _, _ in IR_DEPTHS], [e for _, _, _, e, _ in IR_DEPTHS], fmt="s", c="k", label="Croll 2010, O'Donovan 2010")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.35, 10); ax.set_ylim(0.3, 6000)
ax.set_xlabel("wavelength (µm)"); ax.set_ylabel("eclipse depth (ppm)"); ax.legend(fontsize=8)
ax.set_title("TrES-2b dayside: best model per chemistry variant")
fig.tight_layout(); fig.savefig(ROOT / "out" / f"10_spectra_{POST}.png", dpi=120)
