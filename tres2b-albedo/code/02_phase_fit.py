"""Joint fit: transit geometry, then a linear model of (chunk polynomials x phase-curve terms).

Stage 1  fit the transit (batman) for Rp/Rs, a/Rs, inc, T0 on detrended in-transit data.
Stage 2  on raw PDCSAP out-of-transit data, solve one linear least-squares system:
           per-chunk quadratic (instrument)  +  planet nightside N*(1-occ)
           + planet day-night A*(1-cos)/2*(1-occ)  +  beaming B*sin  +  ellipsoidal E*(-cos 2x)
         Planet terms are linear given the occultation shape occ(phase) from stage 1.
Stage 3  injection-recovery: add a known signal, refit, check it comes back. The fit is linear in
         the injected shapes, so this checks the code, not whether a signal stands above the noise.
"""
import sys, warnings
import numpy as np
import lightkurve as lk
import batman
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
ROOT = sys.argv[1]
P = 2.47061344
T0g = 2454955.762517

# ---------- load raw PDCSAP (normalised per quarter), trim post-gap ramps ----------
sr = lk.search_lightcurve("KIC 11446443", mission="Kepler", author="Kepler", exptime=1800)
lcc = sr.download_all(download_dir=f"{ROOT}/data", flux_column="pdcsap_flux", quality_bitmask="hard")
T, F, Q = [], [], []
for lc in lcc:
    lc = lc.remove_nans().normalize()
    t = np.asarray(lc.time.value, float) + 2454833.0
    f = np.asarray(getattr(lc.flux.value, "unmasked", lc.flux.value), float)
    T.append(t); F.append(f); Q.append(np.full(t.size, lc.quarter))
t, f, q = map(np.concatenate, (T, F, Q))
o = np.argsort(t); t, f, q = t[o], f[o], q[o]

# chunk boundaries: gaps > 0.5 d or quarter change; drop first 1.0 d after each boundary
gap = np.r_[True, (np.diff(t) > 0.5) | (np.diff(q) != 0)]
seg = np.cumsum(gap) - 1
seg_start = np.array([t[seg == s].min() for s in range(seg.max() + 1)])
keep = (t - seg_start[seg]) > 1.0
t, f, seg = t[keep], f[keep], seg[keep]

# ---------- stage 1: transit fit on locally normalised transits ----------
def phase(tt, T0): return ((tt - T0) / P + 0.5) % 1 - 0.5   # transit at 0, eclipse at +/-0.5

ph = phase(t, T0g)
near = np.abs(ph) < 0.08
# local linear normalisation around each transit from wings 0.04<|ph|<0.08
ep = np.round((t - T0g) / P).astype(int)
fn = f.copy()
for e in np.unique(ep[near]):
    m = near & (ep == e)
    w = m & (np.abs(ph) > 0.04)
    if w.sum() < 4: fn[m] = np.nan; continue
    c = np.polyfit(t[w], f[w], 1); fn[m] = f[m] / np.polyval(c, t[m])
sel = near & np.isfinite(fn)
tt, ff = t[sel], fn[sel]

def tmodel(p, tt):
    T0, rp, ars, inc = p
    pr = batman.TransitParams()
    pr.t0, pr.per, pr.rp, pr.a, pr.inc = T0, P, rp, ars, inc
    pr.ecc, pr.w, pr.limb_dark, pr.u = 0.0, 90.0, "quadratic", [0.33, 0.29]  # Kepler-band LD near Sun-like star (fixed, approximate)
    m = batman.TransitModel(pr, tt, supersample_factor=15, exp_time=1765.5 / 86400)  # LC cadence smearing
    return m.light_curve(pr)

res = least_squares(lambda p: tmodel(p, tt) - ff, [T0g, 0.125, 7.9, 83.9],
                    bounds=([T0g - 0.01, 0.05, 4, 75], [T0g + 0.01, 0.25, 15, 90]))
T0, rp, ars, inc = res.x
b = ars * np.cos(np.radians(inc))
J = res.jac; cov = np.linalg.inv(J.T @ J) * np.mean(res.fun ** 2)
err = np.sqrt(np.diag(cov))
print(f"TRANSIT  Rp/Rs={rp:.4f}±{err[1]:.4f}  a/Rs={ars:.3f}±{err[2]:.3f}  inc={inc:.3f}±{err[3]:.3f}  b={b:.3f}  (b>1-Rp/Rs={1-rp:.3f} => grazing: {b > 1 - rp})")
print(f"         depth~{(1 - tmodel(res.x, np.array([T0]))[0]) * 1e6:.0f} ppm   resid rms {np.std(res.fun) * 1e6:.0f} ppm")

# ---------- occultation shape occ(t) in [0,1] via batman secondary ----------
pr = batman.TransitParams()
pr.t0, pr.per, pr.rp, pr.a, pr.inc = T0, P, rp, ars, inc
pr.ecc, pr.w, pr.limb_dark, pr.u = 0.0, 90.0, "uniform", []
pr.fp, pr.t_secondary = 1.0, T0 + P / 2
def occ_of(tt):
    m = batman.TransitModel(pr, tt, transittype="secondary", supersample_factor=15, exp_time=1765.5 / 86400)
    return (2.0 - m.light_curve(pr))       # light_curve = 1 + fp*(1-occ)  => occ = 2 - lc

# ---------- stage 2: linear joint fit on out-of-transit data ----------
ph = phase(t, T0)
oot = np.abs(ph) > 0.045 + 0.01               # transit half-width ~0.04 in phase for this geometry
t2, f2, s2 = t[oot], f[oot], seg[oot]
x = 2 * np.pi * ((t2 - T0) / P)               # orbital angle, 0 at transit
occ = occ_of(t2)

def design(tt_x, occ_, s_, chunk_days=5.0):
    cols, names = [], []
    tt_abs = T0 + tt_x / (2 * np.pi) * P
    # sub-chunk each segment into ~chunk_days pieces, quadratic in local time
    sub = s_ * 1000 + np.floor((tt_abs - seg_start_kept[s_]) / chunk_days).astype(int)
    for u in np.unique(sub):
        m = (sub == u).astype(float); tl = (tt_abs - tt_abs[sub == u].mean()) * m
        cols += [m, tl, tl ** 2]; names += ["c0", "c1", "c2"]
    planet = 1 - occ_
    cols += [planet, (1 - np.cos(tt_x)) / 2 * planet, np.sin(tt_x), -np.cos(2 * tt_x)]
    names += ["N", "A", "B", "E"]
    return np.vstack(cols).T, names

seg_start_kept = np.array([t[seg == s].min() if np.any(seg == s) else 0 for s in range(seg.max() + 1)])

def solve(yy):
    X, names = design(x, occ, s2)
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    r = yy - X @ beta
    # sigma-clip once
    k = np.abs(r - np.median(r)) < 5 * 1.4826 * np.median(np.abs(r - np.median(r)))
    beta, *_ = np.linalg.lstsq(X[k], yy[k], rcond=None)
    r = yy[k] - X[k] @ beta
    s2_ = np.var(r)
    cov = np.linalg.pinv(X[k].T @ X[k]) * s2_
    return beta[-4:] * 1e6, np.sqrt(np.diag(cov))[-4:] * 1e6, np.std(r) * 1e6, X, beta

pl, pe, rms, X, beta = solve(f2)
labels = ["Nightside  N", "Day-night  A", "Beaming    B", "Ellipsoid  E"]
print(f"\nPHASE CURVE (ppm)   residual rms {rms:.0f} ppm/30-min, N={f2.size}")
for l, v, e in zip(labels, pl, pe): print(f"  {l} = {v:6.2f} ± {e:.2f}")
day = pl[0] + pl[1]
print(f"  Dayside flux N+A = {day:.2f} ppm  (eclipse depth, after the grazing fraction occ_max={occ.max():.3f}: {day * occ.max():.2f} ppm)")
rpa2 = (rp / ars) ** 2
print(f"  (Rp/a)^2 = {rpa2 * 1e6:.1f} ppm  =>  if ALL dayside light were reflected, Ag <= {day / (rpa2 * 1e6):.4f}")

np.savez(f"{ROOT}/out/fit.npz", t=t2, f=f2, x=x, occ=occ, X=X, beta=beta, T0=T0, rp=rp, ars=ars, inc=inc, pl=pl, pe=pe)

# ---------- stage 3: injection-recovery ----------
print("\nINJECTION-RECOVERY (inject on top of real data, report recovered - original)")
for inj in [(0, 6, 0, 0), (0, 0, 0, 3), (2, 4, 1, 1.5)]:
    xx = x
    sig = (inj[0] * (1 - occ) + inj[1] * (1 - np.cos(xx)) / 2 * (1 - occ) + inj[2] * np.sin(xx) - inj[3] * np.cos(2 * xx)) * 1e-6
    pj, _, _, _, _ = solve(f2 * (1 + sig))
    print("  injected", inj, " recovered delta", tuple(np.round(pj - pl, 2)))
