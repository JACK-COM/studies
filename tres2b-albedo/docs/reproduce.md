# Reproducing the analysis

The published run used Python 3.12.9 on an Apple-silicon Mac (arm64). A fresh environment built from `requirements.lock` reproduces the first-pass numbers exactly; the full sampling runs have been repeated only in the original environment. What each script does is in [methods.md](methods.md).

## Environment

```sh
uv venv --python 3.12.9 .venv
VIRTUAL_ENV=.venv uv pip sync requirements.lock
```

`uv pip sync` installs exactly the locked set and nothing else. Keep it that way: petitRADTRANS can pull in `mpi4py`, which fails on import on a machine without an MPI library, and the lockfile leaves it out on purpose.

## Data

All inputs are public and downloaded by the scripts. Nothing in `data/` is committed.

| What | Fetched by | Size |
|---|---|---|
| Kepler and TESS light curves (MAST, via lightkurve) | scripts `01`, `02`, `04`, `06`, `09` | about 190 MB |
| Kepler, TESS and Spitzer IRAC response curves | `00_fetch_bands.py` | under 50 kB |
| LDTk stellar spectra | `08_ldtk.py` | cached in `data/ldtk/` |
| petitRADTRANS opacities and chemistry tables | petitRADTRANS, on first use | about 3.6 GB in its own input-data folder |

Run `code/prt_defaults.py` once per machine before scripts `07` and `10`, so petitRADTRANS never stops to ask which of several opacity files to use.

## Run order

Scripts `01` to `07` take the study folder as their one argument; `08` onward find it themselves. Run from the study folder, with `-u` so a redirected log fills as the script runs.

```sh
PY=".venv/bin/python -u -I -W ignore"
$PY code/00_fetch_bands.py
for n in 01_fetch_fold 02_phase_fit 03_robust_albedo 04_tess 05_ir_albedo 06_beaming_systematics; do
  $PY code/$n.py "$PWD" > out/$n.log
done
$PY code/prt_defaults.py
$PY code/07_prt_dayside.py "$PWD" > out/07_grid.log     # optional: superseded by 10
$PY code/08_ldtk.py
$PY code/09_gp_nuts.py                       > out/09_morris.log
$PY code/09_gp_nuts.py --gp2 --rho-free      > out/09_gp2_rhofree.log
$PY code/09_gp_nuts.py --sap                 > out/09_sap_morris.log
$PY code/09_gp_nuts.py --sap --gp2 --rho-free > out/09_sap_gp2.log
$PY code/10_dayside_bands.py --posterior rhofree_gp2_sap > out/10_gp2_sap.log
```

Create `out/` first. Each `09` run writes `out/nuts_<tag>.npz`, where the tag names its flags; `10 --posterior <tag>` reads one.

## Run times

On the published machine, each `09` fit took 111 to 207 minutes with its two chains in parallel, and `10` took about 50 minutes. The other scripts take seconds to a few minutes, plus download time on first run.

## What should match

The files in `results/` come from the published run. Fits from `09` are seeded and should reproduce to within floating-point differences on the same platform; on other hardware, expect agreement within the Monte Carlo error each log reports (`mcse_mean`). `08_ldtk.py` is now seeded. The published `09` fits used an earlier unseeded run whose coefficients differ from `results/ldtk.json` in the fourth decimal place; the fits widen the limb-darkening prior to σ = 0.05, so the difference does not reach the results.
