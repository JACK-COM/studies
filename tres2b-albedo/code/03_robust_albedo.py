"""(a) Robustness: refit with different instrument-chunk lengths; a real planet signal holds still.
(b) Reflected vs thermal: how much of the 6.5 ppm dayside could be glow, as a function of dayside T.
(c) Plot binned residual phase curve with the fitted planet model.
Reuses 02's design by importing it would re-download; instead re-run its fit function on saved arrays.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1]
d = np.load(f"{ROOT}/out/fit.npz")
t, f, x, occ = d["t"], d["f"], d["x"], d["occ"]
T0, rp, ars = float(d["T0"]), float(d["rp"]), float(d["ars"])
P = 2.47061344

# segments: rebuild from gaps (same rule as 02, post-trim data)
seg = np.cumsum(np.r_[True, np.diff(t) > 0.5]) - 1

def fit(chunk_days, order=2):
    cols = []
    for s in np.unique(seg):
        ms = seg == s; t0s = t[ms].min()
        sub = np.floor((t - t0s) / chunk_days).astype(int)
        for u in np.unique(sub[ms]):
            m = (ms & (sub == u)).astype(float); tl = (t - t[ms & (sub == u)].mean()) * m
            cols += [m * tl ** k for k in range(order + 1)]
    pl = 1 - occ
    cols += [pl, (1 - np.cos(x)) / 2 * pl, np.sin(x), -np.cos(2 * x)]
    X = np.vstack(cols).T
    b, *_ = np.linalg.lstsq(X, f, rcond=None); r = f - X @ b
    k = np.abs(r - np.median(r)) < 5 * 1.4826 * np.median(np.abs(r - np.median(r)))
    b, *_ = np.linalg.lstsq(X[k], f[k], rcond=None); r = f[k] - X[k] @ b
    cov = np.linalg.pinv(X[k].T @ X[k]) * np.var(r)
    c4 = cov[-4:, -4:] * 1e12
    day_e = np.sqrt(c4[0, 0] + c4[1, 1] + 2 * c4[0, 1])
    return b[-4:] * 1e6, np.sqrt(np.diag(c4)), day_e, X, b

print("(a) ROBUSTNESS to instrument-model flexibility (ppm)")
print("  chunk  order |   N        A        B        E      | dayside N+A")
for cd, od in [(2.5, 1), (5, 2), (10, 2), (10, 3), (20, 3)]:
    v, e, de, _, _ = fit(cd, od)
    print(f"  {cd:5.1f}  {od}     | " + "  ".join(f"{a:5.2f}±{b:.2f}" for a, b in zip(v, e)) + f" | {v[0] + v[1]:5.2f}±{de:.2f}")

# ---- (b) thermal contribution in the Kepler band ----
h, c, kB = 6.626e-34, 2.998e8, 1.381e-23
lam = np.linspace(0.42e-6, 0.90e-6, 500)
# Kepler response approximated as triangle peaking ~0.6 um (rough; real curve is tabulated)
resp = np.interp(lam, [0.42e-6, 0.60e-6, 0.90e-6], [0.1, 1.0, 0.2])
def band(T): return np.trapezoid(resp * lam / (lam ** 5 * (np.exp(h * c / (lam * kB * T)) - 1)), lam)
Ts = 5850.0  # TrES-2 host Teff: Barclay et al. 2012 Table 1, 5850 ± 50 K (attributed to Sozzetti et al.)
v, e, de, X, beta = fit(5, 2)
day = v[0] + v[1]
rpa2 = (rp / ars) ** 2 * 1e6
print(f"\n(b) dayside {day:.2f}±{de:.2f} ppm; (Rp/a)^2 = {rpa2:.0f} ppm")
print(f"  T_eq full-redistribution {Ts * np.sqrt(1 / ars) * 0.25 ** 0.25:.0f} K; dayside no-redistribution {Ts * np.sqrt(1 / ars) * (2 / 3) ** 0.25:.0f} K")
print("  T_day[K]  thermal[ppm]  => Ag = (dayside - thermal)/(Rp/a)^2")
for Td in [1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100]:
    th = rp ** 2 * band(Td) / band(Ts) * 1e6
    print(f"  {Td:6d}   {th:8.2f}       Ag = {(day - th) / rpa2:+.4f}  (1-sigma range {(day - de - th) / rpa2:+.4f} .. {(day + de - th) / rpa2:+.4f})")

# ---- (c) plot ----
inst = X[:, :-4] @ beta[:-4]
resid = (f / inst - 1) * 1e6
ph = ((t - T0) / P) % 1
xs = np.linspace(0, 2 * np.pi, 1000)
from importlib import import_module
bins = np.linspace(0, 1, 41); bc = 0.5 * (bins[1:] + bins[:-1])
idx = np.digitize(ph, bins) - 1
bm = np.array([np.mean(resid[idx == i]) if (idx == i).sum() > 50 else np.nan for i in range(40)])
be = np.array([np.std(resid[idx == i]) / np.sqrt((idx == i).sum()) if (idx == i).sum() > 50 else np.nan for i in range(40)])
o = np.argsort(ph)
model = (X[:, -4:] @ beta[-4:]) * 1e6
fig, ax = plt.subplots(figsize=(10, 5))
ax.errorbar(bc, bm, be, fmt="o", c="k", label="Kepler, 40 bins (instrument model removed)")
ax.plot(ph[o], model[o], c="C3", lw=2, label="fit: planet + beaming + ellipsoidal")
ax.plot(ph[o], (X[o, -3] * beta[-3] + X[o, -4] * beta[-4]) * 1e6, c="C1", ls="--", label="planet light only")
ax.set_xlabel("orbital phase (transit = 0, eclipse = 0.5)"); ax.set_ylabel("ppm")
ax.set_title("TrES-2b: the whole planet signal is ~10 ppm; dayside light ~6.5 ppm")
ax.legend(fontsize=8); ax.set_ylim(-8, 14); fig.tight_layout()
fig.savefig(f"{ROOT}/out/03_phase_curve.png", dpi=110)
