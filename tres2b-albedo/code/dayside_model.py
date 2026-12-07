"""petitRADTRANS 3.4 dayside forward model (thermal + reflected), shared by 10 and later scripts.

Guillot (2010) dayside temperature profile, parameterised by the equilibrium temperature T_eq and
gamma (visible-to-IR opacity ratio; gamma > 1 is an inversion). pRT's guillot_dayside takes T_eq and
sets T_irr = sqrt(2) T_eq internally, with redistribution 0.5 (dayside average); so the T_eq gridded
here is T_irr / sqrt(2), not T_irr. Fixed: IR opacity kappa_ir = 0.01 cm2/g, T_int = 200 K, solar
metallicity, C/O 0.55, equilibrium chemistry from pRT's precalculated table. Species outside
`species` plus H2/He/H/H-/e- are dropped, so mass fractions need not sum to 1.
Reflected light is total(scattering on, star irradiating) minus thermal(scattering off); that
difference also holds scattered thermal light, so "thermal" means the scattering-off emission.
Opacity choices are named explicitly because pRT prompts interactively when a species has several
files; CIA defaults are pinned by code/prt_defaults.py (run once per machine).
"""
import numpy as np
from petitRADTRANS.radtrans import Radtrans
from petitRADTRANS import physics
from petitRADTRANS.chemistry.pre_calculated_chemistry import pre_calculated_equilibrium_chemistry_table as chem

P = np.logspace(-6, 2, 80)          # bar
WAVE = np.array([0.34, 10.6])       # um; covers Kepler (from 0.348) and IRAC ch4 (to 10.5)

MOL = [("H2O__POKAZATEL", "H2O"), ("CO", "CO"), ("CH4__YT34to10.R1000_0.3-50mu", "CH4"), ("CO2", "CO2")]
ALK_ALLARD = [("Na__NewAllard", "Na"), ("K__Allard", "K")]
ALK_BURROWS = [("Na__Burrows", "Na"), ("K__Burrows", "K")]
TIOVO = [("TiO__McKemmish", "TiO"), ("VO__VOMYT", "VO")]
VARIANTS = {"alk": ("Na/K, Allard wings", MOL + ALK_ALLARD),
            "bur": ("Na/K, Burrows wings", MOL + ALK_BURROWS),
            "tio": ("Na/K Allard + TiO/VO", MOL + ALK_ALLARD + TIOVO)}

class Dayside:
    def __init__(self, species, gravity_cgs, star_teff, star_radius_cm, semimajor_cm):
        self.species, self.g = species, gravity_cgs
        self.irr = dict(star_effective_temperature=star_teff, star_radius=star_radius_cm,
                        orbit_semi_major_axis=semimajor_cm, irradiation_geometry="dayside_ave")
        kw = dict(pressures=P, line_species=[n for n, _ in species], rayleigh_species=["H2", "He"],
                  gas_continuum_contributors=["H2--H2", "H2--He", "H-"], wavelength_boundaries=WAVE,
                  line_opacity_mode="c-k")
        self.rt_th = Radtrans(**kw, scattering_in_emission=False)
        self.rt_sc = Radtrans(**kw, scattering_in_emission=True)

    def __call__(self, T_eq, gamma, kappa_ir=0.01, T_int=200.0):
        """Returns (lam_um, F_thermal, F_total, T_profile); fluxes are F_lambda in erg/s/cm2/cm."""
        T = physics.temperature_profile_function_guillot_dayside(P, kappa_ir, gamma, np.full_like(P, self.g), T_int, T_eq)
        mf, mmw, *_ = chem.interpolate_mass_fractions(np.full_like(P, 0.55), np.zeros_like(P), T, P, full=True)
        mass = {name: mf[key] for name, key in self.species}
        for s in ("H2", "He", "H", "H-", "e-"): mass[s] = mf[s]     # H- continuum needs H and e-
        common = dict(temperatures=T, mass_fractions=mass, mean_molar_masses=mmw, reference_gravity=self.g)
        w, f_th, _ = self.rt_th.calculate_flux(**common)
        _, f_tot, _ = self.rt_sc.calculate_flux(**common, **self.irr)
        return w * 1e4, f_th, f_tot, T
