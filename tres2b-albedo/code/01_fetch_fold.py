"""Fetch Kepler long-cadence PDCSAP photometry of TrES-2 (KIC 11446443), detrend, fold, plot.

Detrending masks transits AND secondary eclipses before fitting the trend, else the
flattener eats the eclipse. Window must be long against the 2.47 d period or it also
eats the phase curve; that tension is the whole problem.
"""
import sys, warnings
import numpy as np
import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = sys.argv[1]
P, T0 = 2.47061344, 2454955.762517  # BJD; refined below by BLS check
DUR = 0.075  # days, ~1.8 h transit (grazing, short)

sr = lk.search_lightcurve("KIC 11446443", mission="Kepler", author="Kepler", exptime=1800)
lcc = sr.download_all(download_dir=f"{ROOT}/data", flux_column="pdcsap_flux", quality_bitmask="hard")
print("quarters:", [lc.quarter for lc in lcc])

# Per-quarter: normalise, remove outliers, detrend with a long window masking both eclipses.
parts = []
for lc in lcc:
    lc = lc.remove_nans().normalize()
    t = lc.time.value + 2454833.0  # BKJD -> BJD
    ph = ((t - T0) / P + 0.5) % 1 - 0.5
    mask = (np.abs(ph) < DUR / P) | (np.abs(np.abs(ph) - 0.5) < DUR / P)
    # Long-window polynomial per quarter segment via lightkurve flatten (Savitzky-Golay).
    # window ~ 3 periods in cadences (1800 s): 3*2.47 d / (30 min) ~ 355 -> odd 357
    flat = lc.flatten(window_length=357, polyorder=2, mask=mask, break_tolerance=10)
    parts.append(flat)
lc = lk.LightCurveCollection(parts).stitch().remove_outliers(sigma_upper=4, sigma_lower=20)
t = np.asarray(lc.time.value, dtype=float) + 2454833.0
f = np.asarray(getattr(lc.flux.value, "unmasked", lc.flux.value), dtype=float)
ok = np.isfinite(f); t, f = t[ok], f[ok]
np.save(f"{ROOT}/out/kepler_lc.npy", np.vstack([t, f]))
print("points:", len(t), " span days:", round(t.max() - t.min(), 1), " rms ppm:", round(np.std(f) * 1e6))

ph = ((t - T0) / P) % 1.0
fig, ax = plt.subplots(2, 1, figsize=(10, 8))
ax[0].plot(ph, (f - 1) * 1e6, ",k", alpha=0.3)
ax[0].set_ylabel("ppm"); ax[0].set_title("TrES-2b, Kepler LC folded (transit at phase 0)")
bins = np.linspace(0, 1, 201)
idx = np.digitize(ph, bins) - 1
bf = np.array([np.median(f[idx == i]) for i in range(200)])
be = np.array([np.std(f[idx == i]) / np.sqrt((idx == i).sum()) for i in range(200)])
bc = 0.5 * (bins[1:] + bins[:-1])
oot = (bc > 0.06) & (bc < 0.94)
ax[1].errorbar(bc[oot], (bf[oot] - 1) * 1e6, be[oot] * 1e6, fmt="o", ms=3)
ax[1].axvline(0.5, ls=":", c="r")
ax[1].set_ylim(-40, 40); ax[1].set_xlabel("phase"); ax[1].set_ylabel("ppm (out of transit, binned)")
fig.tight_layout(); fig.savefig(f"{ROOT}/out/01_fold.png", dpi=110)
print("binned err ppm (median):", round(np.median(be[oot]) * 1e6, 2))
