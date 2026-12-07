"""Why is our beaming amplitude ~3 sigma below Barclay et al. 2012 (3.44 ± 0.34 ppm)?

Fitter: Frisch-Waugh-Lovell. The instrument model (per-chunk polynomials) is block-diagonal,
so project it out chunk by chunk and regress the residual data on the residual planet basis.
Identical estimates to the full joint least-squares of 02/03, at a memory cost that lets
1-minute data (~1.7M points) run. 02's dense matrix was 211 MB for 40k points.

Tests, each a way the beaming term could be biased:
  A  flux product: PDCSAP (pipeline-detrended) vs SAP (raw aperture)
  B  season jackknife: Kepler rolled 90 deg each quarter, putting the star on 4 different
     CCD modules; a real planet signal is the same in every season, a detector one is not
  C  cadence: long (30 min) vs short (1 min)
  D  momentum dumps: drop data within 0.25 d after each reaction-wheel desaturation
     (quality bit 32); dumps recur every ~3 d, near the 2.47 d orbit
"""
import sys, warnings
import numpy as np
import lightkurve as lk
import batman

warnings.filterwarnings("ignore")
ROOT = sys.argv[1]
k = np.load(f"{ROOT}/out/fit.npz", mmap_mode="r")
T0, rp, ars, inc = (float(k[n]) for n in ("T0", "rp", "ars", "inc"))
P = 2.47061344

def occ_of(t):
    pr = batman.TransitParams()
    pr.t0, pr.per, pr.rp, pr.a, pr.inc, pr.ecc, pr.w = T0, P, rp, ars, inc, 0.0, 90.0
    pr.limb_dark, pr.u, pr.fp, pr.t_secondary = "uniform", [], 1.0, T0 + P / 2
    return 2.0 - batman.TransitModel(pr, t, transittype="secondary").light_curve(pr)

def load(exptime, column):
    sr = lk.search_lightcurve("KIC 11446443", mission="Kepler", author="Kepler", exptime=exptime)
    out = []
    # quality_bitmask="none": lightkurve's DEFAULT mask contains the desaturation bit (32), so
    # masking at download deletes the very cadences test D needs to locate the dumps.
    DEFAULT = lk.utils.KeplerQualityFlags.DEFAULT_BITMASK
    for lc in sr.download_all(download_dir=f"{ROOT}/data", flux_column=column, quality_bitmask="none"):
        q = np.asarray(lc.quality)
        t = np.asarray(lc.time.value, float) + 2454833.0
        f = np.asarray(getattr(lc.flux.value, "unmasked", lc.flux.value), float)
        desat = t[(q & 32) > 0]
        bad = (q & DEFAULT) > 0                          # default exclusions, dump cadences included
        ok = np.isfinite(f) & ~bad
        out.append(dict(t=t[ok], f=f[ok] / np.nanmedian(f[ok]), quarter=lc.quarter, season=lc.season if hasattr(lc, "season") else lc.quarter % 4, desat=desat))
    return out

def fit(parts, chunk_days=5.0, order=2, trim_desat=0.0, seasons=None):
    XtX = np.zeros((4, 4)); Xty = np.zeros(4); rss = 0.0; n = 0
    for p in parts:
        if seasons is not None and p["season"] not in seasons: continue
        t, f = p["t"], p["f"]
        keep = np.ones(t.size, bool)
        if trim_desat > 0 and p["desat"].size:
            j = np.searchsorted(p["desat"], t, side="right") - 1
            dt = np.where(j >= 0, t - p["desat"][np.clip(j, 0, None)], np.inf)
            keep &= dt > trim_desat
        ph = ((t - T0) / P + 0.5) % 1 - 0.5
        keep &= np.abs(ph) > 0.055                      # out of transit
        t, f = t[keep], f[keep]
        if t.size < 100: continue
        # segment at gaps, trim 1 d after each gap start (thermal settling), then chunk
        seg = np.cumsum(np.r_[True, np.diff(t) > 0.5]) - 1
        s0 = np.array([t[seg == s].min() for s in range(seg.max() + 1)])
        m = (t - s0[seg]) > 1.0
        t, f, seg, s0 = t[m], f[m], seg[m], s0
        x = 2 * np.pi * (t - T0) / P
        occ = occ_of(t)
        Z = np.vstack([1 - occ, (1 - np.cos(x)) / 2 * (1 - occ), np.sin(x), -np.cos(2 * x)]).T
        chunk = seg * 10000 + np.floor((t - s0[seg]) / chunk_days).astype(int)
        for u in np.unique(chunk):
            w = chunk == u
            if w.sum() < 10 * (order + 1): continue
            tl = t[w] - t[w].mean()
            A = np.vstack([tl ** i for i in range(order + 1)]).T
            Qm, _ = np.linalg.qr(A)
            fy = f[w] - Qm @ (Qm.T @ f[w]); Zr = Z[w] - Qm @ (Qm.T @ Z[w])   # project out instrument
            XtX += Zr.T @ Zr; Xty += Zr.T @ fy; rss += fy @ fy; n += w.sum()
    beta = np.linalg.solve(XtX, Xty)
    # residual variance from the projected regression; white-noise errors (red noise judged by jackknife)
    s2 = (rss - beta @ Xty) / max(n - 4, 1)
    err = np.sqrt(np.diag(np.linalg.inv(XtX)) * s2)
    return beta * 1e6, err * 1e6, n

def show(label, r):
    v, e, n = r
    print(f"  {label:38s} N={v[0]:5.2f}±{e[0]:.2f}  A={v[1]:5.2f}±{e[1]:.2f}  B={v[2]:5.2f}±{e[2]:.2f}  E={v[3]:5.2f}±{e[3]:.2f}  day={v[0] + v[1]:5.2f}  n={n}")

print("Barclay et al. 2012: Ab 3.44 +0.35/-0.33, Ae 2.79 +0.44/-0.62, eclipse 6.5 +1.7/-1.8 ppm\n")
LC_pdc = load(1800, "pdcsap_flux"); LC_sap = load(1800, "sap_flux")
nd = np.concatenate([p["desat"] for p in LC_pdc])
print(f"desaturation events found: {nd.size}, median spacing {np.median(np.diff(np.sort(nd))):.2f} d (test D is void if 0)\n")
print("A  flux product (long cadence)")
show("LC PDCSAP", fit(LC_pdc))
show("LC SAP", fit(LC_sap))
show("LC SAP, cubic 2.5 d chunks", fit(LC_sap, 2.5, 3))
print("\nD  momentum dumps")
for tr in [0.1, 0.25, 0.5]:
    show(f"LC PDCSAP, drop {tr} d after desat", fit(LC_pdc, trim_desat=tr))
print("\nB  season jackknife (long cadence PDCSAP)")
seasons = sorted({p["season"] for p in LC_pdc})
for s in seasons:
    show(f"season {s} only", fit(LC_pdc, seasons={s}))
print("\nC  short cadence")
SC_pdc = load(60, "pdcsap_flux")
print(f"  SC quarters: {sorted({p['quarter'] for p in SC_pdc})}")
show("SC PDCSAP", fit(SC_pdc))
show("LC PDCSAP, same quarters as SC", fit([p for p in LC_pdc if p["quarter"] in {s['quarter'] for s in SC_pdc}]))
