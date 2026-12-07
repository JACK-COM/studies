"""Joint Bayesian fit of the Kepler long-cadence light curve, after the method of Morris, Heng &
Kitzmann 2024 (arXiv:2401.13635): transit + eclipse + phase curve + beaming + ellipsoidal,
a Matern-3/2 Gaussian process (quasiseparable, O(N)) for correlated noise plus white jitter,
sampled with NUTS. Replaces the least-squares chunk polynomials of 02/03/06.

Stack: jaxoplanet 0.2.0 (quadratic limb-darkened transit, exposure integration), tinygp 0.3.1
(quasisep Matern32), numpyro 0.22 (NUTS). Limb darkening sampled as Kipping (2013) q1/q2 with
Gaussian priors on u1,u2 from LDTk (08). Planet occultation: analytic overlap of a uniform
planet disk by the stellar disk. Circular orbit.

Mean model, in ppm relative to each quarter's level c_q:
  m(t) = c_q + transit(t) + B sin x - E cos 2x + [Fn + (Fd - Fn)(1 - cos x)/2] (1 - occ(t)),
  x = 2 pi (t - T0) / P.  Fd = dayside (eclipse depth), Fn = nightside.
GP timescale rho fixed at 30 d as Morris et al. did (a free rho can absorb the 2.47 d signal);
`--rho-free` samples it with a prior above 5 d as the sensitivity case.

Usage: code/09_gp_nuts.py [--probe] [--rho-free] [--samples N] [--diag] [--hess] [--psd] [--gp2] [--sap]
  --hess: conditioning of the posterior at the start point, by parameter.
  --diag: short run (100 warmup, 50 samples, one chain) reporting leapfrog steps per iteration.
Run with python -u: stdout is block-buffered when redirected to a log.
"""
import os, sys, json, time, warnings
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")   # parallel chains
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from tinygp import GaussianProcess, kernels
from jaxoplanet.orbits.keplerian import Central, Body, System
from jaxoplanet.light_curves import limb_dark_light_curve
from common import ROOT, P_ORB, EXPTIME_LC, kepler_fits
import lightkurve as lk

PROBE, RHO_FREE = "--probe" in sys.argv, "--rho-free" in sys.argv
DIAG, GP2, SAP = "--diag" in sys.argv, "--gp2" in sys.argv, "--sap" in sys.argv
NS = int(sys.argv[sys.argv.index("--samples") + 1]) if "--samples" in sys.argv else 1000
rp0, ars0, inc0, T00 = kepler_fits()
ld = json.load(open(ROOT / "out" / "ldtk.json"))["kepler"]

# ---------------- data ----------------
sr = lk.search_lightcurve("KIC 11446443", mission="Kepler", author="Kepler", exptime=1800)
T, Y, Qi = [], [], []
# --sap: Morris et al. 2024's input, SAP flux with SingleScale CBVs 1-8 fitted under an L2 penalty alpha = 1e-4,
# on the unmasked light curve; default is PDCSAP.
from lightkurve.correctors import CBVCorrector
for i, lc in enumerate(sr.download_all(download_dir=str(ROOT / "data"), flux_column="sap_flux" if SAP else "pdcsap_flux",
                                       quality_bitmask="default")):
    lc = lc.remove_nans()
    if SAP:
        lc = CBVCorrector(lc).correct_gaussian_prior(alpha=1e-4).remove_nans()
    t = np.asarray(lc.time.value, float) + 2454833.0
    f = np.asarray(getattr(lc.flux.value, "unmasked", lc.flux.value), float)
    y = (f / np.median(f) - 1) * 1e6
    gap = np.r_[True, np.diff(t) > 0.5]; s0 = t[gap][np.cumsum(gap) - 1]
    keep = (t - s0) > 1.0                                   # thermal settling after gaps
    T.append(t[keep]); Y.append(y[keep]); Qi.append(np.full(keep.sum(), i))
t, y, qi = map(np.concatenate, (T, Y, Qi)); o = np.argsort(t); t, y, qi = t[o], y[o], qi[o]
nq = qi.max() + 1
# clip >5 sigma outliers out of transit only (running median), keep every in-transit point
ph = ((t - T00) / P_ORB + 0.5) % 1 - 0.5
from scipy.ndimage import median_filter
r = y - median_filter(y, 49); mad = 1.4826 * np.median(np.abs(r))
ok = (np.abs(ph) < 0.06) | (np.abs(r) < 5 * mad)
t, y, qi, ph = t[ok], y[ok], qi[ok], ph[ok]
it = np.where(np.abs(ph) < 0.06)[0]                        # transit window indices (static)
ec = np.where(np.abs(np.abs(ph) - 0.5) < 0.06)[0]          # eclipse window indices (static)
SIG_F = float(np.std(y[np.abs(ph) >= 0.06]))               # out-of-transit flux std (ppm), sets the GP amplitude prior
print(f"sigma_f = {SIG_F:.1f} ppm; N = {t.size} points, {nq} quarters, {it.size} in transit windows, {ec.size} in eclipse windows")
tref = T00 + P_ORB * np.round((np.median(t) - T00) / P_ORB)  # reference epoch mid-baseline: decorrelates T0 and P
tj, yj, qj = jnp.asarray(t), jnp.asarray(y), jnp.asarray(qi)
# Exposure sub-samples (days). Equal weights on 7 points including both ends approximate the 29.4 min
# box slightly too wide (variance 1/9 vs 1/12 of the exposure squared); the midpoint rule
# ((np.arange(7) + 0.5) / 7 - 0.5) is exact in the limit. Kept as published: changing it means rerunning 09.
OFFS = np.linspace(-0.5, 0.5, 7) * EXPTIME_LC

def overlap_fraction(d, p):
    """Fraction of a uniform disk of radius p (centre distance d from a unit disk) that the unit disk covers.
    Double-where: jnp.where differentiates every branch, and arccos(+-1) or sqrt(0) in an unused branch
    has an infinite derivative that turns the whole gradient NaN. Feed the partial branch safe inputs."""
    full = d <= 1 - p
    none = d >= 1 + p
    partial = ~(full | none)
    ds = jnp.where(partial, d, 1.0)                     # d = 1 is a genuine partial overlap for 0 < p < 1
    eps = 1e-12
    a1 = jnp.clip((ds ** 2 + p ** 2 - 1) / (2 * ds * p), -1 + eps, 1 - eps)
    a2 = jnp.clip((ds ** 2 + 1 - p ** 2) / (2 * ds), -1 + eps, 1 - eps)
    rad = jnp.clip((-ds + p + 1) * (ds + p - 1) * (ds - p + 1) * (ds + p + 1), eps, None)
    area = p ** 2 * jnp.arccos(a1) + jnp.arccos(a2) - 0.5 * jnp.sqrt(rad)
    return jnp.where(full, 1.0, jnp.where(none, 0.0, area / (jnp.pi * p ** 2)))

def components(T0, period, rp, b, ars, u1, u2):
    # jaxoplanet takes period OR semimajor; build the star from both so a/R* is exact for this period
    star = Central.from_orbital_properties(period=period, semimajor=ars, radius=1.0)
    sysm = System(star).add_body(period=period, time_transit=T0, radius=rp, impact_param=b)
    # transit (relative flux change), integrated over the exposure by sub-sampling
    lcf = limb_dark_light_curve(sysm, u1, u2)
    tt = tj[it][:, None] + OFFS[None, :]
    flux_sub = lcf(tt.ravel())
    flux_sub = flux_sub.reshape(-1) if flux_sub.ndim == 1 else flux_sub[:, 0]   # one body: (N,) or (N, 1)
    transit = jnp.mean(flux_sub.reshape(tt.shape), axis=1)
    # occultation: planet behind the star (z < 0 relative to observer in jaxoplanet's convention, checked in --probe)
    te = tj[ec][:, None] + OFFS[None, :]
    body = sysm.bodies[0]
    x, yy, z = body.relative_position(te.ravel())
    d = jnp.sqrt(x ** 2 + yy ** 2).reshape(te.shape)
    behind = z.reshape(te.shape) < 0
    occ = jnp.mean(jnp.where(behind, overlap_fraction(d, rp), 0.0), axis=1)
    return transit, occ, (x, yy, z)

def mean_model(params):
    T0, period, rp, b, ars, u1, u2, B, E, Fd, Fn, cq = params
    transit, occ, _ = components(T0, period, rp, b, ars, u1, u2)
    xph = 2 * jnp.pi * (tj - T0) / period
    occ_full = jnp.zeros_like(tj).at[ec].set(occ)
    tr_full = jnp.zeros_like(tj).at[it].set(transit * 1e6)
    planet = (Fn + (Fd - Fn) * (1 - jnp.cos(xph)) / 2) * (1 - occ_full)
    return cq[qj] + tr_full + B * jnp.sin(xph) - E * jnp.cos(2 * xph) + planet

def model():
    # T0, P sampled as O(1) offsets: their posterior widths (~1e-5 d, ~1e-7 d) are 1e7 below the other scales,
    # and an identity start metric needs thousands of steps to cross that. Priors unchanged: N(tref, 0.01), N(P_ORB, 1e-4).
    T0 = numpyro.deterministic("T0", tref + 1e-5 * numpyro.sample("dT0", dist.Normal(0, 1e3)))
    period = numpyro.deterministic("P", P_ORB + 1e-7 * numpyro.sample("dP", dist.Normal(0, 1e3)))
    rp = numpyro.sample("rp", dist.Uniform(0.08, 0.2))
    b = numpyro.sample("b", dist.Uniform(0.0, 1.0))
    ars = numpyro.sample("ars", dist.Uniform(5.0, 12.0))
    q1 = numpyro.sample("q1", dist.Uniform(0, 1)); q2 = numpyro.sample("q2", dist.Uniform(0, 1))
    u1 = numpyro.deterministic("u1", 2 * jnp.sqrt(q1) * q2); u2 = numpyro.deterministic("u2", jnp.sqrt(q1) * (1 - 2 * q2))
    numpyro.factor("ld_prior", dist.Normal(ld["u1"], max(ld["e_u1"], 0.05)).log_prob(u1) + dist.Normal(ld["u2"], max(ld["e_u2"], 0.05)).log_prob(u2))
    B = numpyro.sample("B", dist.Normal(0, 20)); E = numpyro.sample("E", dist.Normal(0, 20))
    Fd = numpyro.sample("Fd", dist.Normal(0, 50)); Fn = numpyro.sample("Fn", dist.Normal(0, 50))
    cq = numpyro.sample("cq", dist.Normal(0, 200).expand([nq]))
    # Morris et al. 2024 Table 1: sigma_GP ~ N(sigma_f, 0.1 sigma_f) on [0, 10 sigma_f]. sigma_f is undefined there;
    # read here as the std of the out-of-transit flux. A loose prior (N(ln 20, 2) on ln sigma) let the MAP run to
    # sigma ~ 17000 ppm, where the rho = 30 d GP is rough enough on day scales to absorb the phase curve.
    sig = numpyro.sample("sig_gp", dist.TruncatedNormal(SIG_F, 0.1 * SIG_F, low=0.0, high=10 * SIG_F))
    rho = numpyro.sample("rho", dist.Uniform(5.0, 60.0)) if RHO_FREE else 30.0
    ln_jit = numpyro.sample("ln_jit", dist.Normal(np.log(60), 1))
    mu = mean_model((T0, period, rp, b, ars, u1, u2, B, E, Fd, Fn, cq))
    k = kernels.quasisep.Matern32(scale=rho, sigma=sig)
    if GP2:
        # Second term for the 1-20 d excess the 30 d Matern cannot shape (residual PSD, --psd): SHO with Q = 1/sqrt(2)
        # (Foreman-Mackey et al. 2017). A coherent 2.47 d signal over ~580 orbits is not absorbed; the noise power at
        # that period widens the phase-curve posteriors instead.
        sig2 = numpyro.sample("sig2", dist.HalfNormal(300.0))
        rho2 = numpyro.sample("rho2", dist.LogUniform(0.05, 30.0))
        k = k + kernels.quasisep.SHO(omega=2 * jnp.pi / rho2, quality=1 / jnp.sqrt(2.0), sigma=sig2)
    gp = GaussianProcess(k, tj, diag=jnp.exp(2 * ln_jit))
    numpyro.sample("obs", gp.numpyro_dist(), obs=yj - mu)

b0 = ars0 * np.cos(np.radians(inc0))
init = dict(dT0=0.0, dP=0.0, rp=rp0, b=b0, ars=ars0, q1=0.36, q2=0.3, B=2.0, E=3.0, Fd=7.0, Fn=4.0,
            cq=np.zeros(nq), sig_gp=SIG_F, ln_jit=np.log(60))
if RHO_FREE: init["rho"] = 30.0
if GP2: init.update(sig2=150.0, rho2=10.0)

if PROBE:
    # geometry checks that can fail: transit depth near 14000 ppm at T0; occultation 1 at T0+P/2 (planet behind), 0 at T0
    tr_, occ_, (x, yy, z) = components(tref, P_ORB, rp0, b0, ars0, 0.4, 0.25)
    print("min transit (ppm):", float(jnp.min(tr_)) * 1e6)
    print("max occultation:", float(jnp.max(occ_)), " z sign at eclipse windows (mean):", float(jnp.mean(z)))
    f = jax.jit(lambda p: numpyro.infer.util.log_density(model, (), {}, p)[0])
    t0 = time.time(); v = f(init); v.block_until_ready(); t1 = time.time(); f(init).block_until_ready(); t2 = time.time()
    g = jax.jit(jax.grad(lambda p: numpyro.infer.util.log_density(model, (), {}, p)[0]))
    gv = g(init); t3 = time.time(); g(init); t4 = time.time()
    bad = [k for k, v in gv.items() if not np.all(np.isfinite(np.asarray(v)))]
    print("gradient finite for every parameter:", not bad, bad)
    print(f"log density {float(v):.1f}; eval {t2 - t1:.3f} s (compile {t1 - t0:.1f} s); grad {t4 - t3:.3f} s")
    sys.exit()

if "--hess" in sys.argv:
    # Conditioning of the potential in numpyro's unconstrained space at the start point: the direction with the
    # largest curvature sets the step size, the smallest sets the trajectory length; their ratio^0.5 ~ steps/iter.
    from numpyro.infer.util import initialize_model
    from jax.flatten_util import ravel_pytree
    info = initialize_model(jax.random.PRNGKey(0), model, init_strategy=init_to_value(values=init))
    u0 = info.param_info.z; flat, unrav = ravel_pytree(u0)
    # ravel_pytree flattens a dict in sorted-key order; label in that order
    names = [f"{k}[{i}]" if np.ndim(v) else k for k, v in sorted(u0.items()) for i in range(max(1, np.size(v)))]
    H = np.asarray(jax.hessian(lambda x: info.potential_fn(unrav(x)))(flat))
    d = np.sqrt(np.abs(np.diag(H))); C = H / np.outer(d, d)
    for lab, M in (("raw", H), ("diag-scaled", C)):
        w = np.linalg.eigvalsh(M); print(f"{lab}: eigenvalues min {w.min():.3g} max {w.max():.3g}, negative {np.sum(w < 0)}")
    w, V = np.linalg.eigh(C)
    for j in (0, 1, -2, -1):
        top = np.argsort(-np.abs(V[:, j]))[:4]
        print(f"  scaled eig {w[j]:.3g}: " + ", ".join(f"{names[i]} {V[i, j]:+.2f}" for i in top))
    print("curvature per parameter (diag of H): " + ", ".join(f"{n} {h:.2g}" for n, h in zip(names, np.diag(H)) if not n.startswith("cq")))
    sys.exit()
def map_start():
    """MAP by L-BFGS in numpyro's unconstrained space, then the inverse Hessian there as the starting mass matrix
    (optimise-then-sample, as in the exoplanet/jaxoplanet workflow). Without it NUTS sat at max tree depth
    (1023 steps/iter, 0 divergences) with diagonal or dense adaptation: the start was a saddle and scales spanned many orders of
    magnitude (not logged; about 12 after the reparametrisation, out/09_diag2.log)."""
    from numpyro.infer.util import initialize_model
    from jax.flatten_util import ravel_pytree
    from scipy.optimize import minimize
    info = initialize_model(jax.random.PRNGKey(0), model, init_strategy=init_to_value(values=init))
    flat0, unrav = ravel_pytree(info.param_info.z)
    U = jax.jit(lambda x: info.potential_fn(unrav(x))); vg = jax.jit(jax.value_and_grad(lambda x: info.potential_fn(unrav(x))))
    t0 = time.time()
    r = minimize(lambda x: tuple(np.asarray(v, float) for v in vg(x)), np.asarray(flat0), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=20000, maxcor=30, ftol=1e-15, gtol=1e-6))   # flat phase-curve directions need tight tolerances
    if not r.success:
        sys.exit(f"MAP failed: {r.message}; NUTS would start from an unconverged point")
    H = np.asarray(jax.hessian(U)(r.x)); w, V = np.linalg.eigh(H)
    print(f"MAP: {r.message} after {r.nit} iterations, {time.time() - t0:.0f} s; potential {float(U(flat0)):.1f} -> {r.fun:.1f}; "
          f"Hessian eigenvalues {w.min():.3g}..{w.max():.3g}, negative {np.sum(w <= 0)}")
    w = np.clip(w, w.max() * 1e-14, None)                    # a non-positive direction gets a wide metric, not a crash
    inv_m = (V / w) @ V.T
    z = unrav(jnp.asarray(r.x)); cons = info.postprocess_fn(z)
    start = {k: np.asarray(cons[k]) for k in init}
    print("MAP values: " + ", ".join(f"{k} {float(start[k]):.5g}" for k in ("rp", "b", "ars", "B", "E", "Fd", "Fn", "sig_gp", "ln_jit") + (("sig2", "rho2") if GP2 else ()) + (("rho",) if RHO_FREE else ())))
    return start, inv_m

start, inv_m = map_start()
if "--psd" in sys.argv:
    # Where is the correlated noise? Lomb-Scargle of the MAP residuals (data - mean model, no GP), against the PSD
    # the GP + jitter would imply. Power above the model at a period range names the timescale the noise model misses.
    from astropy.timeseries import LombScargle
    q1, q2 = float(start["q1"]), float(start["q2"])
    par = (tref + 1e-5 * float(start["dT0"]), P_ORB + 1e-7 * float(start["dP"]), float(start["rp"]), float(start["b"]),
           float(start["ars"]), 2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2), float(start["B"]), float(start["E"]),
           float(start["Fd"]), float(start["Fn"]), jnp.asarray(start["cq"]))
    res = np.asarray(yj - mean_model(par))
    fr = np.logspace(np.log10(1 / 200), np.log10(20), 400)          # 1/d: periods 200 d to 1.2 h
    pw = LombScargle(t, res, normalization="psd").power(fr) / t.size  # ~ variance per frequency bin
    # Compare like with like: the same periodogram on simulated GP + jitter draws at the same timestamps
    # (an analytic PSD needs Lomb-Scargle's normalisation matched to the sampling, which is easy to get wrong).
    jit = np.exp(float(start["ln_jit"])); bins = [(60, 200), (20, 60), (7, 20), (3, 7), (2.3, 2.7), (1, 2.2), (0.25, 1), (0.08, 0.25)]
    def binned(series):
        pw_ = LombScargle(t, series, normalization="psd").power(fr)
        return [float(np.mean(pw_[(1 / fr >= lo) & (1 / fr < hi)])) for lo, hi in bins]
    def demean(v):          # per-quarter median removed, as the data were normalised; applied to sims alike
        v = np.array(v, float)
        for q in range(nq): v[qi == q] -= np.median(v[qi == q])
        return v
    # res carries the GP part offset by c_q (the two trade level at the MAP), so restore c_q and demean per quarter
    clean = demean(res + np.asarray(start["cq"])[qi]); obs_b = binned(clean)
    def sim(sig, n=3):
        k_ = kernels.quasisep.Matern32(scale=30.0, sigma=sig)
        out = [binned(demean(GaussianProcess(k_, tj, diag=jit ** 2).sample(jax.random.PRNGKey(i)))) for i in range(n)]
        return np.mean(out, axis=0)
    if GP2 or RHO_FREE:
        print("note: simulated noise is the single 30 d Matern term only; the fitted SHO term and free rho are not simulated")
    s1, s2 = sim(SIG_F), sim(float(start["sig_gp"]))
    print(f"residual std {res.std():.1f} ppm (cq-restored, demeaned {clean.std():.1f}), jitter {jit:.1f} ppm; mean LS power per period band, data vs simulated noise models")
    print("  period band (d)    data   GP(sig_f)+jit   GP(MAP sig)+jit")
    for (lo, hi), o_, a_, b_ in zip(bins, obs_b, s1, s2):
        print(f"  {lo:6.2f}-{hi:<6.2f}  {o_:9.3g}  {a_:12.3g}  {b_:14.3g}")
    np.savez(ROOT / "out" / "09_psd.npz", fr=fr, pw=pw, res=res, t=t)
    sys.exit()
kernel = NUTS(model, init_strategy=init_to_value(values=start), inverse_mass_matrix=inv_m, dense_mass=True,
              target_accept_prob=0.85)
if DIAG:
    mcmc = MCMC(kernel, num_warmup=100, num_samples=50, num_chains=1, progress_bar=False)
    t0 = time.time(); mcmc.run(jax.random.PRNGKey(7), extra_fields=("num_steps", "diverging"))
    ns = np.asarray(mcmc.get_extra_fields()["num_steps"])
    print(f"diag: {(time.time() - t0) / 60:.1f} min for 150 iterations; sampling-phase steps/iter "
          f"median {np.median(ns):.0f}, max {ns.max()}, divergences {int(np.sum(mcmc.get_extra_fields()['diverging']))}")
    sys.exit()
# Both chains start at the MAP (no over-dispersed start), so r_hat checks agreement after warmup, not
# convergence from different starting points.
mcmc = MCMC(kernel, num_warmup=NS, num_samples=NS, num_chains=2, chain_method="parallel", progress_bar=False)
t0 = time.time(); mcmc.run(jax.random.PRNGKey(7), extra_fields=("num_steps", "diverging"))
ef = mcmc.get_extra_fields()
print(f"sampled in {(time.time() - t0) / 60:.1f} min; steps/iter median {np.median(ef['num_steps']):.0f}, divergences {int(np.sum(ef['diverging']))}")
s = mcmc.get_samples()
import arviz as az
idata = az.from_numpyro(mcmc)
summ = az.summary(idata, var_names=["Fd", "Fn", "B", "E", "rp", "b", "ars", "u1", "u2", "sig_gp", "ln_jit"] + (["rho"] if RHO_FREE else []) + (["sig2", "rho2"] if GP2 else []), round_to=4)
print(summ.to_string())
tag = ("rhofree" if RHO_FREE else "rho30") + ("_gp2" if GP2 else "") + ("_sap" if SAP else "")
np.savez(ROOT / "out" / f"nuts_{tag}.npz", **{k: np.asarray(v) for k, v in s.items()})
Ag = np.asarray(s["Fd"]) / 1e6 / (np.asarray(s["rp"]) / np.asarray(s["ars"])) ** 2
print(f"dayside-only geometric albedo bound Ag(all reflected) = {np.median(Ag):.4f} [{np.percentile(Ag, 16):.4f}, {np.percentile(Ag, 84):.4f}]")
