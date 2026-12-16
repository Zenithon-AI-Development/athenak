"""
Two-temperature anisotropic conduction: electron heat reaches e_ele (issue #232, 3T 2/4).

Builds src/pgen/unit_tests/acond_ele_energy_test.cpp
(-D PROBLEM=unit_tests/acond_ele_energy_test) into tst/build_unit and runs one leg per
test function (problem/check override), asserting each leg exited 0.

BACKGROUND.  The anisotropic Braginskii conduction operator diffused only the total
energy u0(IEN), on one temperature.  The 3T formulation recovers e_ion = E - KE - ME -
e_ele by subtraction, so heat conducted by the electrons landed on the ions and T_e
never felt electron conduction.  #232 adds <mhd> acond_ele_energy (default false =>
byte-identical): electrons conduct on grad T_e with kappa_e(T_e) into e_ele and E, ions
on grad T_i with kappa_i(T_i) into E only, each with the same Sharma-Hammett slopes and
Larsen form as the single-T flux.

Oracle: Layer 1 -- analytic.  The discrete-Neumann cosine is an exact eigenvector of the
linearised conduction operator, so each species' mode decays as exp(lambda_s t),
lambda_s = -(2 D_s/dx^2)(1 - cos(pi/N)), D_s = kappa_s(T_s0)/(d e_s/d T_s), kappa_s built
in the test from the braginskii:: primitives with the species' own n, Z, m, T, with the
parallel coefficient for a mode along B (mode, mode_ion) and the perpendicular one for a
mode across B (perp) (Braginskii 1965; same eigenmode oracle as
test_verify_aniso_conduction_multiblock).  The other species stays put to round-off.
oblique/tab: per-species energy conservation in the insulated box, the T_e and T_i
maximum principles, d(e_ele) = d(IEN) when T_i is uniform.  RED before #232: e_ele never
changes, so the T_e mode ratio is 1 instead of 1/e and e_ion absorbs the electron heat.
"""

# Modules
import os

import test_suite.testutils as testutils

_NAME = "acond_ele_energy_test"


def _table_path(name):
    """Absolute path to a real IONMIX table (the binary runs from tst/build_unit)."""
    return os.path.join(testutils._repo_root(), "inputs", "ionmix", name)


def _run(args, what):
    passed = testutils.run_unit_test(_NAME, args=args)
    assert passed, f"{_NAME} ({what}) reported a failing check (nonzero exit)"


def test_mode():
    """T_e mode along B decays at kappa_par,e; T_i (uniform) stays put."""
    _run(["problem/check=mode"], "mode")


def test_mode_ion():
    """Ions only: T_i mode along B decays at kappa_par,i; e_ele stays put."""
    _run(
        [
            "problem/check=mode_ion",
            "mhd/acond_incl_e=false",
            "problem/amp=0.0",
            "problem/amp_i=1.0e-4",
        ],
        "mode_ion",
    )


def test_mode_z3():
    """Z=3: f_e=4/3 != f_i=4 (catches a swapped species scale), electron mode."""
    _run(["problem/check=mode", "mhd/acond_zbar=3.0"], "mode Z=3")


def test_mode_ion_z3():
    """Z=3, ions only: the ion mode on the f_i = 1+Z scale."""
    _run(
        [
            "problem/check=mode_ion",
            "mhd/acond_zbar=3.0",
            "mhd/acond_incl_e=false",
            "problem/amp=0.0",
            "problem/amp_i=1.0e-4",
        ],
        "mode_ion Z=3",
    )


def test_perp():
    """T_e and T_i modes across B decay at their own kappa_perp."""
    _run(
        [
            "problem/check=perp",
            "problem/b_angle_deg=90",
            "problem/amp_i=1.0e-4",
            # weakly magnetized (omega_ce tau_e ~ 3): kperp/kpar ~ 0.1 keeps the RKL2
            # stage count (set by kpar) small while kperp still differs from kpar
            "problem/B0=1.0e-6",
        ],
        "perp",
    )


def test_gate_off_baseline():
    """Default-off: e_ele unchanged (round-off) while IEN conducts."""
    _run(["problem/check=off", "mhd/acond_ele_energy=false"], "off")


def test_oblique_2d():
    """2D oblique field: per-species conservation and maximum principles."""
    _run(
        [
            "problem/check=oblique",
            "mesh/nx2=64",
            "meshblock/nx2=32",
            "problem/b_angle_deg=30",
            "problem/amp=0.5",
            "problem/amp_i=0.5",
        ],
        "oblique",
    )


def test_tabulated():
    """tabulated_3t + acond_eos_aware: d(e_ele) = d(IEN), T_i unchanged."""
    _run(
        [
            "problem/check=tab",
            "mhd/eos=tabulated_3t",
            "mhd/acond_eos_aware=true",
            f"mhd/eos_table={_table_path('al-imx-004.cn4')}",
            "mhd/eos_mass_per_ion=4.4804e-23",
            "mhd/acond_temp_conv=11604.518",  # eV -> K
            "mhd/acond_dens_conv=2.2319e28",  # g/cc -> Al ion number density [m^-3]
            "problem/amp=0.3",
            "mhd/acond_zbar=3.0",  # aluminium-like ion: Z and m_i consistent with table
            "mhd/acond_mi_si=4.4804e-26",
            # code energies = cgs/1e14: c_v,e*(gamma-1) ~ 0.006 < 1, so the run is
            # stable only with the species-heat-capacity explicit dt (#232)
            "units/velocity_cgs=1e7",
        ],
        "tab",
    )
