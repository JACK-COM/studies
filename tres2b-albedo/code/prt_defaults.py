"""Pin petitRADTRANS default input files so a run never stops at pRT's interactive file prompt.

Pinned: the H2-H2 and H2-He collision-induced absorption tables, which start at 0.6 and 0.5 um. The
models run from 0.34 um, so below those limits CIA is outside its tables (pRT's out-of-range behaviour
is unverified; in the blue, Rayleigh scattering and H- dominate the continuum, so the effect is
probably small but has not been measured).
Run once per machine: .venv/bin/python -I code/prt_defaults.py
"""
from petitRADTRANS.config import petitradtrans_config_parser as c

BASE = c.get_input_data_path()
PINS = [
    "opacities/continuum/collision_induced_absorptions/H2--H2/H2--H2-NatAbund/H2--H2-NatAbund__BoRi.R831_0.6-250mu.ciatable.petitRADTRANS.h5",
    "opacities/continuum/collision_induced_absorptions/H2--He/H2--He-NatAbund/H2--He-NatAbund__BoRi.DeltaWavenumber2_0.5-500mu.ciatable.petitRADTRANS.h5",
]
for rel in PINS:
    c.set_default_file(f"{BASE}/{rel}")
    print("pinned", rel.rsplit("/", 1)[1])
