"""Limb-darkening priors from LDTk (Parviainen & Aigrain 2015) for the Kepler and TESS bands,
using SWEET-Cat stellar parameters with inflated errors. Scripts 02 and 04 predate this and use
fixed guesses (Kepler [0.33, 0.29], TESS [0.25, 0.30]); 09 uses these coefficients as priors.
Output: out/ldtk.json with quadratic u1, u2 and their uncertainties per band.
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
from common import ROOT, TEFF, LOGG, FEH
from ldtk import LDPSetCreator, tess, kepler
import numpy as np

np.random.seed(2015)  # LDTk samples with numpy's global generator; unseeded, u1/u2 move ~1e-4 between runs
# Inflate: SWEET-Cat errors are spectroscopic-internal; 13 K is below typical systematic floors.
teff = (TEFF, 50.0); logg = (LOGG, 0.05); z = (FEH, 0.05)
sc = LDPSetCreator(teff=teff, logg=logg, z=z, filters=[kepler, tess], cache=str(ROOT / "data" / "ldtk"))
ps = sc.create_profiles(nsamples=2000)
ps.resample_linear_z(300)
qc, qe = ps.coeffs_qd(do_mc=True, n_mc_samples=10000)
out = {}
for name, c, e in zip(["kepler", "tess"], qc, qe):
    out[name] = {"u1": float(c[0]), "u2": float(c[1]), "e_u1": float(e[0]), "e_u2": float(e[1])}
    print(f"{name:7s} u1 = {c[0]:.3f} ± {e[0]:.3f}   u2 = {c[1]:.3f} ± {e[1]:.3f}")
with open(ROOT / "out" / "ldtk.json", "w") as f:
    json.dump(out, f, indent=1)
