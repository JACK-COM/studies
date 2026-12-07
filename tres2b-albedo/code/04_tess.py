"""TESS secondary eclipse of TrES-2b, and a joint Kepler+TESS constraint on (T_day, Ag).

Forecast first: predicted TESS eclipse depth vs dayside T, so we know before measuring
what precision would actually discriminate.
Measure: per-eclipse local linear baseline, one common depth (low-SNR standard).
Null test: run the identical estimator at off-eclipse phases (0.25..0.40, 0.60..0.75) where
no eclipse exists; the scatter of those fake "depths" is the empirical error bar, red noise
included. The formal error is not trusted on its own.
"""
import sys, warnings
import numpy as np
import lightkurve as lk
import batman
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
ROOT = sys.argv[1]
P = 2.47061344
k = np.load(f"{ROOT}/out/fit.npz")
rp_k, ars, inc, T0k = float(k["rp"]), float(k["ars"]), float(k["inc"]), float(k["T0"])
KEP_DAY, KEP_ERR = 7.03, 2.32   # from 03 (5-day chunks); systematic spread 6.8-7.8

# ---------- bands (approximate response curves; real ones are tabulated) ----------
h, c, kB = 6.626e-34, 2.998e8, 1.381e-23
lam = np.linspace(0.40e-6, 1.05e-6, 800)
R_kep = np.interp(lam, [0.42e-6, 0.60e-6, 0.90e-6], [0.1, 1.0, 0.2], left=0, right=0)
R_tes = np.interp(lam, [0.60e-6, 0.65e-6, 0.95e-6, 1.00e-6], [0.0, 1.0, 1.0, 0.0], left=0, right=0)
def band(T, R): return np.trapezoid(R * lam / (lam ** 5 * (np.exp(h * c / (lam * kB * T)) - 1)), lam)
Ts = 5850.0  # host Teff: Barclay et al. 2012 Table 1, 5850 ± 50 K
def thermal(Td, R, rp): return rp ** 2 * band(Td, R) / band(Ts, R) * 1e6
rpa2 = (rp_k / ars) ** 2 * 1e6

print("FORECAST  T_day  thermal_Kep  thermal_TESS   (reflection adds Ag*%.0f ppm in each band)" % rpa2)
for Td in [1500, 1700, 1800, 1900, 2000]:
    print(f"          {Td}   {thermal(Td, R_kep, rp_k):6.1f}       {thermal(Td, R_tes, rp_k):6.1f}")

# ---------- TESS data ----------
sr = lk.search_lightcurve("TIC 399860444", mission="TESS", author="SPOC", exptime=120)
print("\nsectors:", sorted(set(sr.table["mission"])))
lcc = sr.download_all(download_dir=f"{ROOT}/data", flux_column="pdcsap_flux", quality_bitmask="hard")
T, F = [], []
for lc in lcc:
    lc = lc.remove_nans().normalize()
    T.append(np.asarray(lc.time.value, float) + 2457000.0)   # BTJD -> BJD
    F.append(np.asarray(getattr(lc.flux.value, "unmasked", lc.flux.value), float))
t, f = np.concatenate(T), np.concatenate(F)
o = np.argsort(t); t, f = t[o], f[o]
good = np.isfinite(f); t, f = t[good], f[good]
print(f"TESS points {t.size}, 2-min rms {np.std(f) * 1e6:.0f} ppm")

# ---------- transit: refit T0 (ephemeris drift) and Rp/Rs in TESS band; geometry fixed ----------
n = np.round((t.mean() - T0k) / P); T0g = T0k + n * P
ph = ((t - T0g) / P + 0.5) % 1 - 0.5
near = np.abs(ph) < 0.08
ep = np.round((t - T0g) / P).astype(int)
fn = np.full_like(f, np.nan)
for e in np.unique(ep[near]):
    m = near & (ep == e); w = m & (np.abs(ph) > 0.045)
    if w.sum() > 10: fn[m] = f[m] / np.polyval(np.polyfit(t[w], f[w], 1), t[m])
s = near & np.isfinite(fn)
def tm(p, tt, kind="primary"):
    pr = batman.TransitParams()
    pr.t0, pr.per, pr.rp, pr.a, pr.inc, pr.ecc, pr.w = p[0], P, p[1], ars, inc, 0.0, 90.0
    pr.limb_dark, pr.u = "quadratic", [0.25, 0.30]   # rough TESS-band LD for a G0 star
    return batman.TransitModel(pr, tt, supersample_factor=3, exp_time=120 / 86400).light_curve(pr)
r = least_squares(lambda p: tm(p, t[s]) - fn[s], [T0g, rp_k])
T0t, rp_t = r.x
print(f"TESS transit: T0 shift {(T0t - T0g) * 1440:+.1f} min vs Kepler ephemeris, Rp/Rs={rp_t:.4f} (Kepler {rp_k:.4f})")

# ---------- eclipse estimator: shape from geometry, local linear baseline per event ----------
pr = batman.TransitParams()
pr.t0, pr.per, pr.rp, pr.a, pr.inc, pr.ecc, pr.w = T0t, P, rp_t, ars, inc, 0.0, 90.0
pr.limb_dark, pr.u, pr.fp, pr.t_secondary = "uniform", [], 1.0, T0t + P / 2
def occ_at(tt, center_phase):
    # same occultation shape, translated to an arbitrary phase (for null tests)
    shift = (center_phase - 0.5) * P
    m = batman.TransitModel(pr, tt - shift, transittype="secondary")
    return 2.0 - m.light_curve(pr)

def depth_at(cph, half=0.12):
    phs = ((t - T0t) / P) % 1
    d = (phs - cph + 0.5) % 1 - 0.5
    w = np.abs(d) < half
    ev = np.round((t - T0t) / P - cph).astype(int)
    occ = occ_at(t, cph)
    cols = []
    for e in np.unique(ev[w]):
        m = w & (ev == e)
        if m.sum() < 60 or occ[m].max() < 0.5: continue
        mm = m.astype(float); cols += [mm, (t - t[m].mean()) * mm]
    use = np.any(np.vstack(cols[::2]) > 0, axis=0)
    X = np.vstack(cols + [-occ]).T[use]; y = f[use]
    b, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ b
    kk = np.abs(res) < 5 * 1.4826 * np.median(np.abs(res))
    b, *_ = np.linalg.lstsq(X[kk], y[kk], rcond=None); res = y[kk] - X[kk] @ b
    err = np.sqrt(np.linalg.pinv(X[kk].T @ X[kk])[-1, -1] * np.var(res))
    return b[-1] * 1e6, err * 1e6, len(cols) // 2

D, De, nev = depth_at(0.5)
print(f"\nTESS ECLIPSE DEPTH  {D:+.1f} ± {De:.1f} ppm (formal), {nev} eclipses")
nulls = np.array([depth_at(c)[0] for c in np.r_[np.linspace(0.20, 0.38, 10), np.linspace(0.62, 0.80, 10)]])
print(f"NULL TEST  20 off-eclipse phases: mean {nulls.mean():+.1f}, scatter {nulls.std(ddof=1):.1f} ppm "
      f"(formal predicts {De:.1f}; ratio {nulls.std(ddof=1) / De:.2f} = red-noise inflation)")
Demp = max(De, nulls.std(ddof=1))
print(f"ADOPTED  {D:+.1f} ± {Demp:.1f} ppm;  95% upper limit ~{D + 1.96 * Demp:.0f} ppm")

# positive control: inject a 40 ppm eclipse at a null phase, confirm the estimator sees it
f_save = f.copy(); f = f * (1 - 40e-6 * occ_at(t, 0.30))
print(f"POSITIVE CONTROL  injected 40 ppm at phase 0.30 -> recovered {depth_at(0.30)[0]:+.1f} ppm")
f = f_save

# ---------- joint (T_day, Ag) grid, Ag assumed equal in both bands ----------
Tg = np.arange(1000, 2601, 10); Ag = np.linspace(0, 0.3, 301)
chi = np.zeros((Tg.size, Ag.size))
for i, Td in enumerate(Tg):
    mk = thermal(Td, R_kep, rp_k) + Ag * rpa2
    mt = thermal(Td, R_tes, rp_t) + Ag * (rp_t / ars) ** 2 * 1e6
    chi[i] = ((mk - KEP_DAY) / KEP_ERR) ** 2 + ((mt - D) / Demp) ** 2
L = np.exp(-0.5 * (chi - chi.min()))
pT = L.sum(1); pT /= pT.sum(); pA = L.sum(0); pA /= pA.sum()
def ci(xx, p):
    cdf = np.cumsum(p); return xx[np.searchsorted(cdf, 0.16)], xx[np.searchsorted(cdf, 0.5)], xx[np.searchsorted(cdf, 0.84)], xx[np.searchsorted(cdf, 0.95)]
print(f"\nJOINT (flat priors T 1000-2600 K, Ag 0-0.3):")
print("  T_day 16/50/84/95%%: %d / %d / %d / %d K" % ci(Tg, pT))
print("  Ag    16/50/84/95%%: %.3f / %.3f / %.3f / %.3f" % ci(Ag, pA))
np.savez(f"{ROOT}/out/tess.npz", Tg=Tg, Ag=Ag, L=L, D=D, De=Demp)

# ---------- positive control, done properly: delta vs the un-injected value at each phase ----------
print("\nPOSITIVE CONTROL (recovered minus baseline at same phase), injected 40 ppm:")
deltas = []
for cph in [0.25, 0.30, 0.35, 0.65, 0.70, 0.75]:
    base = depth_at(cph)[0]
    f_save = f.copy(); f = f * (1 - 40e-6 * occ_at(t, cph)); inj = depth_at(cph)[0]; f = f_save
    deltas.append(inj - base); print(f"  phase {cph:.2f}: baseline {base:+.1f}  injected {inj:+.1f}  delta {inj - base:+.2f}")
print(f"  mean delta {np.mean(deltas):.2f} (expect 40)")
# thermal-only brightness-temperature ceiling from TESS alone
for Td in range(1800, 2401, 50):
    if thermal(Td, R_tes, rp_t) > D + 1.96 * Demp: print(f"TESS-alone 95% ceiling on T_day (Ag=0): ~{Td} K"); break
for Td in range(1500, 2401, 10):
    if thermal(Td, R_kep, rp_k) > KEP_DAY + 1.96 * KEP_ERR: print(f"Kepler-alone 95% ceiling on T_day (Ag=0): ~{Td} K"); break
